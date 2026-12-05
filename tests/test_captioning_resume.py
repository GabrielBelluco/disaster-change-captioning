import copy
import contextlib
import io
import json
import os
import random
import signal
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from collections import namedtuple

import numpy as np


class ResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, restore_training, validate_resume, require_disk_space
        import torch
        from captioning.resume import restore_training, validate_resume, require_disk_space

    def test_adam_and_rng_continue_identically(self):
        torch.manual_seed(7)
        models = [torch.nn.Linear(2, 2) for _ in range(3)]
        opt = torch.optim.Adam([p for m in models for p in m.parameters()], lr=.001)
        gen = torch.Generator().manual_seed(17)
        def step(ms, op):
            op.zero_grad()
            sum(m(torch.randn(2, 2)).sum() for m in ms).backward()
            op.step()
        step(models, opt)
        state = {k: copy.deepcopy(m.state_dict()) for k, m in zip(
            ('encoder_dict', 'encoder_trans_dict', 'decoder_dict'), models)}
        state.update(optimizer_dict=copy.deepcopy(opt.state_dict()), torch_rng=torch.get_rng_state(),
                     data_generator_rng=gen.get_state())
        step(models, opt)
        restored = [torch.nn.Linear(2, 2) for _ in range(3)]
        opt2 = torch.optim.Adam([p for m in restored for p in m.parameters()], lr=.5)
        gen2 = torch.Generator()
        restore_training(state, restored, opt2, gen2, cuda=False)
        step(restored, opt2)
        for a, b in zip(models, restored):
            for x, y in zip(a.parameters(), b.parameters()):
                self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(gen.get_state(), gen2.get_state()))
        self.assertEqual(opt2.param_groups[0]['lr'], .001)

    def test_config_and_partial_epoch_rejected(self):
        cfg = dict(manifest_sha256='a', vocab_sha256='b', max_length=551, batch_size=1, seed=7)
        state = {k: {} for k in ('encoder_dict', 'encoder_trans_dict', 'decoder_dict', 'optimizer_dict', 'torch_rng', 'cuda_rng', 'data_generator_rng')}
        state.update(config=cfg, vocab={'word': 0}, epoch=1, steps=10, validation_loss=3.)
        validate_resume(state, {'word': 0}, cfg, 30)
        with self.assertRaises(ValueError):
            validate_resume(state, {'word': 0}, dict(cfg, batch_size=2), 30)
        state['full_epoch'] = False
        with self.assertRaises(ValueError):
            validate_resume(state, {'word': 0}, cfg, 30)

    def test_low_disk_refused(self):
        usage = namedtuple('usage', 'total used free')(100, 99, 1)
        with patch('captioning.resume.shutil.disk_usage', return_value=usage):
            with self.assertRaises(OSError):
                require_disk_space('/tmp', 100)


class SessionResumeTests(unittest.TestCase):
    """Actual session loop, tiny CPU modules/Adam/dropout; no Chg2Cap training."""
    @classmethod
    def setUpClass(cls):
        global torch
        import torch

    def config(self):
        return dict(epochs=4, patience=2, batch_size=2, seed=7, generation_limit=551,
                    checkpoint_minutes=15, max_train_seconds=3600, skip_final_generation=True,
                    train_pairs=9, manifest_sha256='manifest', vocab_sha256='vocab', max_length=551)

    def models(self, seed=7):
        torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
        models=(torch.nn.Identity(), torch.nn.Sequential(torch.nn.Linear(1,4),torch.nn.Dropout(.25)),
                torch.nn.Linear(4,1))
        optimizer=torch.optim.Adam([p for m in models[1:] for p in m.parameters()],lr=.001)
        return models,optimizer,torch.Generator().manual_seed(seed)

    def execute(self, root, trace, pause_step=None, state=None, source=None,
                pause_validation=False, expire=False, periodic=False, fail_step=None,
                descending_validation=False):
        from captioning import train
        from captioning.resume import DeferredStop
        models,opt,gen=self.models()
        cfg=self.config()
        if periodic:cfg['checkpoint_minutes']=0  # Test every batch, not a production setting.
        datasets={'train':torch.utils.data.TensorDataset(torch.arange(9)),
                  'val':torch.utils.data.TensorDataset(torch.arange(3))}
        def loss(encoder,attentive,decoder,batch):
            ids=batch[0]
            trace.append(ids.tolist())
            x=ids.float().view(-1,1)/9 + torch.rand(len(ids),1)*.01
            x=x + random.random()*.01 + float(np.random.random())*.01
            return decoder(attentive(x)).square().mean(),len(ids)
        original=opt.step
        fired=False
        def step(*args,**kwargs):
            nonlocal fired
            if len(trace)==pause_step and not fired:
                fired=True
                os.kill(os.getpid(),signal.SIGINT)  # Signal DURING the Adam call.
            result=original(*args,**kwargs)
            if len(trace)==fail_step:raise RuntimeError('simulated optimizer/device error')
            return result
        opt.step=step
        def val(encoder,attentive,decoder,loader):
            nonlocal fired
            attentive.eval();decoder.eval()
            for batch in loader:
                if pause_validation and not fired:
                    fired=True;os.kill(os.getpid(),signal.SIGINT)
            # Fixed ascending validation isolates patience from random losses.
            return 1. + (len(trace)//5-1)*(-.1 if descending_validation else .1)
        def expired(stop):
            stop.reason='time_budget'
            return True
        root.mkdir()
        with patch.object(train,'batch_loss',side_effect=loss),\
             patch.object(train,'validation_loss',side_effect=val),\
             patch.object(train,'generate_rows',return_value=[]),\
             contextlib.redirect_stdout(io.StringIO()):
            if expire:
                with patch.object(DeferredStop,'requested',expired):
                    result=train.run_training(models,opt,datasets,{'word':0},cfg,root,gen,state,source,cuda=False)
            else:
                result=train.run_training(models,opt,datasets,{'word':0},cfg,root,gen,state,source,cuda=False)
        saved=torch.load(root/'last.pth',map_location='cpu',weights_only=True)
        return result,saved

    def assert_tree_equal(self,a,b):
        if isinstance(a,torch.Tensor):self.assertTrue(torch.equal(a,b));return
        if isinstance(a,dict):
            self.assertEqual(set(a),set(b))
            for key in a:self.assert_tree_equal(a[key],b[key])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.assert_tree_equal(x,y)
        else:self.assertEqual(a,b)

    def assert_continuation(self,pause_step=None,pause_validation=False):
        from captioning.resume import validate_resume,validate_best_source
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            reference_trace=[]
            continuous,expected=self.execute(root/'continuous',reference_trace)
            trace=[]
            paused,state=self.execute(root/'first',trace,pause_step=pause_step,pause_validation=pause_validation)
            self.assertEqual(paused['status'],'paused')
            self.assertEqual(paused['stop_reason'],'user_interrupt')
            self.assertFalse(state['full_epoch'])
            validate_resume(state,{'word':0},self.config(),4)
            source=validate_best_source(state,root/'first/last.pth')
            originals={p.name:p.read_bytes() for p in (root/'first').iterdir() if p.is_file()}
            continued,actual=self.execute(root/'second',trace,state=state,source=source)
            self.assertEqual(continued['stop_reason'],'validation_patience')
            self.assertEqual(continued['training_steps'],continuous['training_steps'])
            self.assertEqual(continued['selected_epoch'],1)
            self.assertEqual(trace,reference_trace)  # Includes short final batch; no repeats/skips.
            for key in ('encoder_dict','encoder_trans_dict','decoder_dict','optimizer_dict',
                        'torch_rng','data_generator_rng','python_rng','numpy_rng'):
                self.assert_tree_equal(actual[key],expected[key])
            for key in ('epoch','phase','next_sample','stale','best_loss'):
                self.assertEqual(actual['loop'][key],expected['loop'][key])
            for a,b in zip(actual['loop']['history'],expected['loop']['history']):
                self.assertEqual({k:v for k,v in a.items() if k!='wall_seconds'},
                                 {k:v for k,v in b.items() if k!='wall_seconds'})
            self.assertEqual(originals,{p.name:p.read_bytes() for p in (root/'first').iterdir() if p.is_file()})
            if source:self.assertEqual((root/'first/best.pth').read_bytes(),(root/'second/best.pth').read_bytes())
            # Best remains selectable against cumulative full-epoch history.
            from captioning.evaluate import validate_checkpoint
            best=torch.load(root/'second/best.pth',map_location='cpu',weights_only=True)
            from data.RSCC.rscc import sha256_file
            best['config']['code_sha256']={p:sha256_file(p) for p in (
                'model/model_encoder.py','model/model_decoder.py','data/RSCC/rscc.py')}
            validate_checkpoint(best,{'word':0},'manifest','vocab',{'max_length':551},root/'second')

    def test_pause_before_first_validation_continues_exactly(self):
        self.assert_continuation(pause_step=2)

    def test_pause_after_best_selection_preserves_patience_and_exact_updates(self):
        self.assert_continuation(pause_step=7)

    def test_pause_in_validation_restarts_validation_not_training(self):
        self.assert_continuation(pause_validation=True)

    def test_time_budget_before_first_batch_is_resumable_without_best(self):
        from captioning.resume import validate_resume,validate_best_source
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);trace=[]
            result,state=self.execute(root/'first',trace,expire=True)
            self.assertEqual(result['status'],'paused')
            self.assertEqual(result['stop_reason'],'time_budget')
            self.assertEqual(result['training_steps'],0)
            self.assertIsNone(result['selected_epoch'])
            self.assertFalse((root/'first/best.pth').exists())
            self.assertEqual(json.loads((root/'first/history.json').read_text()),[])
            validate_resume(state,{'word':0},self.config(),4)
            self.assertIsNone(validate_best_source(state,root/'first/last.pth'))
            result,_=self.execute(root/'second',trace,state=state)
            self.assertEqual(result['status'],'completed')

    def test_periodic_checkpoint_survives_optimizer_error_without_saving_uncertain_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(RuntimeError,'optimizer/device'):
                self.execute(root/'run',[],periodic=True,fail_step=3)
            state=torch.load(root/'run/last.pth',weights_only=True)
            self.assertEqual(state['steps'],2)
            self.assertEqual(state['loop']['next_sample'],4)
            self.assertEqual(json.loads((root/'run/training_budget.json').read_text())['stop_reason'],'error_or_interrupt')

    def test_invalid_cursor_permutation_config_and_missing_best_rejected(self):
        from captioning.resume import validate_resume,validate_best_source
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            _,state=self.execute(root/'run',[],pause_step=7)
            for key,value in [('next_sample',3),('batches',99),('stale',2),('phase','invalid')]:
                broken=copy.deepcopy(state);broken['loop'][key]=value
                with self.assertRaises(ValueError):validate_resume(broken,{'word':0},self.config(),4)
            broken=copy.deepcopy(state);broken['loop']['order']=torch.zeros(9,dtype=torch.long)
            with self.assertRaisesRegex(ValueError,'permutation'):validate_resume(broken,{'word':0},self.config(),4)
            with self.assertRaises(ValueError):validate_resume(state,{'word':0},dict(self.config(),patience=3),4)
            (root/'run/best.pth').write_bytes(b'changed test fixture')
            with self.assertRaisesRegex(ValueError,'best.pth'):validate_best_source(state,root/'run/last.pth')

    def test_atomic_save_failure_preserves_previous_checkpoint(self):
        from captioning.resume import atomic_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'last.pth';path.write_bytes(b'previous checkpoint')
            def fail(state,stream):stream.write(b'partial');raise OSError('disk failure')
            with patch('captioning.resume.torch.save',side_effect=fail),self.assertRaises(OSError):
                atomic_checkpoint(path,{'weight':torch.ones(3)})
            self.assertEqual(path.read_bytes(),b'previous checkpoint')
            self.assertEqual([p.read_bytes() for p in path.parent.glob('*.tmp-*')],[b'partial'])

    def test_best_commit_then_last_failure_can_recover_matching_previous_best(self):
        from captioning import train
        from captioning.resume import atomic_checkpoint,validate_best_source,validate_resume
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);trace=[]
            def fail_last(path,state):
                if path.name=='last.pth' and state['loop']['epoch']==3:
                    raise OSError('last failed after best committed')
                atomic_checkpoint(path,state)
            with patch.object(train,'atomic_checkpoint',side_effect=fail_last):
                with self.assertRaisesRegex(OSError,'last failed'):
                    self.execute(root/'first',trace,periodic=True,descending_validation=True)
            state=torch.load(root/'first/last.pth',weights_only=True)
            self.assertEqual(state['loop']['best_checkpoint']['epoch'],1)
            current_best=torch.load(root/'first/best.pth',weights_only=True)
            self.assertEqual(current_best['epoch'],2)
            selected=validate_best_source(state,root/'first/last.pth')
            self.assertEqual(selected.name,'best-previous.pth')
            validate_resume(state,{'word':0},self.config(),4)
            result,actual=self.execute(root/'second',trace,state=state,source=selected,descending_validation=True)
            expected_trace=[]
            _,expected=self.execute(root/'continuous',expected_trace,descending_validation=True)
            self.assertEqual(trace,expected_trace)
            for key in ('encoder_trans_dict','decoder_dict','optimizer_dict','torch_rng'):
                self.assert_tree_equal(actual[key],expected[key])
            self.assertEqual(result['training_steps'],20)

    def test_deferred_signal_handlers_restore_and_term_is_a_request(self):
        from captioning.resume import DeferredStop
        old={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
        with contextlib.redirect_stdout(io.StringIO()),DeferredStop(3600) as stop:
            os.kill(os.getpid(),signal.SIGTERM)
            self.assertTrue(stop.requested())
            self.assertEqual(stop.reason,'user_terminate')
        self.assertEqual(old,{s:signal.getsignal(s) for s in old})

    def test_real_entrypoint_check_only_accepts_partial_last_without_loading_models(self):
        from captioning import train
        from data.RSCC.rscc import build_vocab,sha256_file
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            _,state=self.execute(root/'source',[],pause_step=2)
            prepared=root/'prepared';prepared.mkdir()
            rows=[dict(id=str(i),scene_id=str(i),group_id=str(i),
                before_pixel_sha256='before-'+str(i),after_pixel_sha256='after-'+str(i),
                split='train' if i<9 else 'val',caption='word') for i in range(12)]
            (prepared/'manifest.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
            vocab=build_vocab(rows[:9])
            (prepared/'vocab.json').write_text(json.dumps(vocab))
            (prepared/'audit.json').write_text('{"max_length":551}')
            state['vocab']=vocab
            state['config'].update(torch=str(torch.__version__),rocm=torch.version.hip,
                manifest_sha256=sha256_file(prepared/'manifest.jsonl'),
                vocab_sha256=sha256_file(prepared/'vocab.json'),
                code_sha256={p:sha256_file(p) for p in ('captioning/train.py','captioning/resume.py',
                    'captioning/losses.py','model/model_encoder.py','model/model_decoder.py','data/RSCC/rscc.py')})
            torch.save(state,root/'source/last.pth')
            args=['train','--prepared',str(prepared),'--image-root',str(root),
                  '--output',str(root/'new'),'--resume',str(root/'source/last.pth'),
                  '--epochs','4','--batch-size','2','--patience','2',
                  '--generation-limit','551','--max-train-seconds','120','--check-only']
            dataset=lambda manifest,image_root,vocab,split,max_length:torch.utils.data.TensorDataset(
                torch.arange(9 if split=='train' else 3))
            with patch('sys.argv',args),patch.object(train,'check_image_hashes'),\
                 patch.object(train,'RSCCDataset',side_effect=dataset),patch.object(train,'Encoder') as encoder,\
                 contextlib.redirect_stdout(io.StringIO()) as stdout:
                train.main()
            self.assertEqual(json.loads(stdout.getvalue())['status'],'inputs_validated_no_training')
            encoder.assert_not_called()
            self.assertFalse((root/'new').exists())


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, select_rows, render_html, validate_checkpoint, main, generate_rows
        import torch
        from captioning.evaluate import select_rows, render_html, validate_checkpoint, main
        from captioning.train import generate_rows
    def rows(self):
        return [dict(id=f'{event}-{i}', event=event, split=split)
                for event in ['A', 'B'] for i, split in enumerate(['train', 'val', 'val', 'val', 'test'])]

    def test_selection_only_val_deterministic(self):
        rows = self.rows()
        a = select_rows(rows, 'sample', 2, 17)
        self.assertEqual(a, select_rows(list(reversed(rows)), 'sample', 2, 17))
        self.assertEqual(len(a), 4)
        self.assertTrue(all(r['split'] == 'val' for r in a))
        self.assertEqual(len(select_rows(rows, 'all')), 6)

    def test_earlier_probes_union_no_duplicates(self):
        rows = self.rows()
        chosen = select_rows(rows, 'sample', 1, 17, True)
        ids = {r['id'] for r in chosen}
        self.assertEqual(len(chosen), len(ids))
        self.assertTrue({r['id'] for r in rows if r['split'] == 'val'} >= ids)
        self.assertTrue({r['id'] for r in [x for x in rows if x['split'] == 'val'][:4]} <= ids)

    def test_reserved_test_selection_and_guard(self):
        rows = self.rows()
        selected = select_rows(rows, 'all', split='test')
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(r['split'] == 'test' for r in selected))
        with self.assertRaises(ValueError):
            select_rows(rows, 'sample', split='test')
        with self.assertRaises(ValueError):
            select_rows(rows, 'all', include_earlier=True, split='test')
        with patch('sys.argv', ['captioning.evaluate', '--output', '/tmp/not-used', '--split', 'test']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit): main()

    def test_invalid_selection_rejected(self):
        with self.assertRaises(ValueError):
            select_rows(self.rows(), 'sample', 10)
        with self.assertRaises(ValueError):
            select_rows([dict(id='x', split='test')], 'all')

    def test_checkpoint_mismatch_and_partial_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'history.json').write_text(json.dumps([dict(epoch=14, full_epoch=True, steps=20, val_loss=2.)]))
            cfg = dict(manifest_sha256='m', vocab_sha256='v', max_length=10,
                       code_sha256={p: 'code' for p in ('model/model_encoder.py', 'model/model_decoder.py', 'data/RSCC/rscc.py')})
            state = dict(vocab={'a': 1}, config=cfg, epoch=14, steps=20, validation_loss=2.)
            with patch('captioning.evaluate.sha256_file', return_value='code'):
                validate_checkpoint(state, {'a': 1}, 'm', 'v', {'max_length': 10}, root)
                with self.assertRaises(ValueError):
                    validate_checkpoint(state, {'a': 1}, 'wrong', 'v', {'max_length': 10}, root)
                (root / 'history.json').write_text(json.dumps([dict(epoch=14, full_epoch=False, steps=20, val_loss=2.)]))
                with self.assertRaises(ValueError):
                    validate_checkpoint(state, {'a': 1}, 'm', 'v', {'max_length': 10}, root)

    def test_gallery_escapes_text_and_names_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'before.png').touch()
            (root / 'after.png').touch()
            row = dict(id='a', before='before.png', after='after.png', caption='<script>bad</script>')
            render_html(root / 'comparison.html', [row], {'best': [dict(id='a', prediction='<b>caption</b>')]},
                        {'best': {'epoch': 14}}, root)
            html = (root / 'comparison.html').read_text()
            self.assertNotIn('<script>', html)
            self.assertIn('&lt;script&gt;', html)
            self.assertIn('época 14', html)
            self.assertIn('src="before.png"', html)

    def test_no_grad_generation_does_not_receive_reference_tokens(self):
        class Encoder:
            def eval(self): pass
            def __call__(self, a, b):
                assert not torch.is_grad_enabled()
                return a, b
        class Decoder:
            def eval(self): pass
            def sample(self, a, b, k):
                assert not torch.is_grad_enabled()
                assert k == 1
                return [2, 4, 3]
        class Dataset:
            records = [dict(split='val', before='a', after='b', caption='reference not passed to decoder')]
            def __getitem__(self, index):
                return torch.zeros(1), torch.zeros(1), None, None, None, None, 'x'
        with patch.object(torch.Tensor, 'cuda', lambda self: self):
            rows = generate_rows(Encoder(), Encoder(), Decoder(), Dataset(), [0], {'<NULL>':0, '<START>':2, '<END>':3, 'building':4})
        self.assertEqual(rows[0]['prediction'], 'building')
        self.assertTrue(rows[0]['ended_with_eos'])
        self.assertFalse(rows[0]['output_cap_reached'])

    def test_existing_output_refused(self):
        with tempfile.TemporaryDirectory() as tmp, patch('sys.argv', ['captioning.evaluate', '--output', tmp]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()

class LossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, trim_padding
        import torch
        from captioning.losses import trim_padding
    def test_padding_trim_preserves_end_tokens_and_full_reference(self):
        tokens = torch.tensor([[2, 8, 3, 0, 0, 0], [2, 9, 10, 11, 3, 0]])
        lengths = torch.tensor([3, 5])
        actual = trim_padding(tokens, lengths)
        self.assertEqual(tuple(actual.shape), (2, 5))
        for i, length in enumerate(lengths):
            self.assertTrue(torch.equal(actual[i, :length], tokens[i, :length]))

    def test_invalid_lengths_rejected(self):
        with self.assertRaises(ValueError):
            trim_padding(torch.zeros(1, 4), torch.tensor([5]))
