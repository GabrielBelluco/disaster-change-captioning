import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from PIL import Image

import json
import hashlib
import contextlib
import numpy as np
import tifffile
from unittest.mock import patch
from data.RSCC.rscc import (RSCCDataset, audit, build_vocab, normalize_record,
                            read_annotations, relative_image_path, resolve_image,
                            tokenize, validate_splits)
from captioning.common import assert_disjoint, group_records
from captioning.prepare import assign_full_splits

from captioning.extract import (JoinedParts, extract_allowed, subset_index,
                               decode_xbd_tiff, convert_xbd, conversion_lock,
                               validate_resume_output, write_conversion_status,
                               main as extract_main)


class TestFullTools(unittest.TestCase):
    def test_joined_parts_match_original_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / str(i) for i in range(3)]
            for p, data in zip(paths, [b'abc', b'', b'defg']):
                p.write_bytes(data)
            with io.BufferedReader(JoinedParts(paths), buffer_size=2) as stream:
                self.assertEqual(stream.read(4), b'abcd')
                self.assertEqual(stream.read(), b'efg')

    def test_extract_only_allowlisted_images(self):
        png = io.BytesIO()
        Image.new('RGB', (512, 512), 'green').save(png, format='PNG')
        packed = io.BytesIO()
        with tarfile.open(fileobj=packed, mode='w:gz') as archive:
            for name in ['EBD/event/images/a.png', '../unsafe.txt']:
                data = png.getvalue() if name.endswith('.png') else b'ignored'
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'out'
            self.assertEqual(extract_allowed(io.BytesIO(packed.getvalue()), {'EBD/event/images/a.png'}, root), 1)
            self.assertFalse((Path(directory) / 'unsafe.txt').exists())
            with self.assertRaises(FileExistsError):
                extract_allowed(io.BytesIO(packed.getvalue()), {'EBD/event/images/a.png'}, root)


class XBDConversionTests(unittest.TestCase):
    def fixture(self):
        rows = []
        pixels = {}
        arrays = {}
        for phase, offset in (('pre',0),('post',20)):
            array = np.zeros((1024,1024,3),dtype=np.int16)
            for part,(x,y) in {1:(0,0),2:(512,0),3:(0,512),4:(512,512)}.items():
                array[y:y+512,x:x+512]=[part*30+offset,part+offset,part*10+offset]
            arrays[phase]=array
        for part in range(1,5):
            row=normalize_record({'pre_image':f'/home/datasets/xbd/images-w512-h512/EVENT/images/EVENT_000001_pre_disaster_part{part}.png',
                'post_image':f'/home/datasets/xbd/images-w512-h512/EVENT/images/EVENT_000001_post_disaster_part{part}.png',
                'change_caption':'Visible change.'})
            rows.append(row)
            x,y={1:(0,0),2:(512,0),3:(0,512),4:(512,512)}[part]
            for field,phase in (('before','pre'),('after','post')):
                pixels[row[field]]=hashlib.sha256(arrays[phase][y:y+512,x:x+512].astype(np.uint8).tobytes()).hexdigest()
        packed=io.BytesIO()
        with tarfile.open(fileobj=packed,mode='w:gz') as archive:
            for phase,array in arrays.items():
                data=io.BytesIO();tifffile.imwrite(data,array,photometric='rgb')
                member=tarfile.TarInfo(f'geotiffs/hold/images/EVENT_000001_{phase}_disaster.tif')
                member.size=len(data.getvalue());archive.addfile(member,io.BytesIO(data.getvalue()))
        return rows,pixels,arrays,packed.getvalue()

    def subset(self,rows,arrays):
        packed=io.BytesIO()
        with tarfile.open(fileobj=packed,mode='w:gz') as archive:
            for row in rows[::-1]:
                part=int(Path(row['before']).stem[-1]);x,y={1:(0,0),2:(512,0),3:(0,512),4:(512,512)}[part]
                for field,phase in (('before','pre'),('after','post')):
                    data=io.BytesIO();Image.fromarray(arrays[phase][y:y+512,x:x+512].astype(np.uint8)).save(data,format='PNG')
                    member=tarfile.TarInfo('xbd_subset/EVENT/images/'+Path(row[field]).name)
                    member.size=len(data.getvalue());archive.addfile(member,io.BytesIO(data.getvalue()))
        return packed.getvalue()

    def test_convert_checks_all_official_pixels_and_temporal_order(self):
        rows,pixels,_,packed=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'xbd'
            result=convert_xbd(io.BytesIO(packed),rows,pixels,root)
            self.assertEqual(result,{'images':8,'originals':2,'official_images_verified':8})
            for relative,expected in pixels.items():
                with Image.open(root/Path(relative).relative_to('xbd')) as image:
                    self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(),expected)
            with self.assertRaises(FileExistsError):convert_xbd(io.BytesIO(packed),rows,pixels,root)

    def test_wrong_quadrant_mapping_rejected(self):
        rows,pixels,_,packed=self.fixture()
        pixels[rows[1]['before']]=pixels[rows[2]['before']]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'pixels disagree'):
                convert_xbd(io.BytesIO(packed),rows,pixels,Path(tmp)/'xbd')

    def test_resume_reuses_exact_bytes_and_preserves_corrupt_or_wrong_pixels(self):
        rows,pixels,_,packed=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'xbd'
            convert_xbd(io.BytesIO(packed),rows,pixels,root)
            paths=[root/Path(r[field]).relative_to('xbd') for r in rows for field in ('before','after')]
            paths[0].unlink()  # Synthetic missing output, never a real dataset.
            paths[1].write_bytes(b'truncated PNG')
            Image.new('RGB',(512,512),'black').save(paths[2])
            damaged={p:p.read_bytes() for p in paths[1:3]}
            valid={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in paths[3:]}
            result=convert_xbd(io.BytesIO(packed),rows,pixels,root,resume=True)
            self.assertEqual(result,{'images':8,'originals':2,'official_images_verified':8,
                                     'reused':5,'written':1,'repaired':2})
            for path,(data,mtime) in valid.items():
                self.assertEqual((path.read_bytes(),path.stat().st_mtime_ns),(data,mtime))
            for path,data in damaged.items():
                backups=list(path.parent.glob(path.name+'.preserved-*'))
                self.assertEqual(len(backups),1)
                self.assertEqual(backups[0].read_bytes(),data)
            for relative,expected in pixels.items():
                with Image.open(root/Path(relative).relative_to('xbd')) as image:
                    self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(),expected)

    def test_interrupted_save_keeps_old_bytes_and_does_not_publish_partial_png(self):
        rows,pixels,_,packed=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'xbd';root.mkdir()
            path=root/Path(rows[0]['before']).relative_to('xbd')
            path.parent.mkdir(parents=True);path.write_bytes(b'old incomplete PNG')
            def interrupted(image, destination, **kwargs):
                destination.write(b'partial new data')
                raise KeyboardInterrupt()
            with patch.object(Image.Image,'save',interrupted),self.assertRaises(KeyboardInterrupt):
                convert_xbd(io.BytesIO(packed),rows,pixels,root,resume=True)
            self.assertEqual(path.read_bytes(),b'old incomplete PNG')
            self.assertEqual([p.read_bytes() for p in path.parent.glob('*.pending-*')],[b'partial new data'])
            result=convert_xbd(io.BytesIO(packed),rows,pixels,root,resume=True)
            self.assertEqual(result['repaired'],1)
            self.assertEqual(result['written'],7)

    def test_resume_rejects_symlinks_and_still_checks_official_pixels(self):
        rows,pixels,_,packed=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'xbd';root.mkdir()
            target=root/Path(rows[0]['before']).relative_to('xbd')
            target.parent.mkdir(parents=True)
            external=Path(tmp)/'external';external.write_bytes(b'protected')
            target.symlink_to(external)
            with self.assertRaisesRegex(ValueError,'symlink'):
                convert_xbd(io.BytesIO(packed),rows,pixels,root,resume=True)
            self.assertEqual(external.read_bytes(),b'protected')
            target.unlink()
            convert_xbd(io.BytesIO(packed),rows,pixels,root,resume=True)
            pixels[rows[0]['before']]='0'*64
            with self.assertRaisesRegex(ValueError,'pixels disagree'):
                convert_xbd(io.BytesIO(packed),rows,pixels,root,resume=True)

    def test_resume_status_history_and_completed_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'xbd';root.mkdir()
            with self.assertRaisesRegex(ValueError,'conversion-status'):
                validate_resume_output(root)
            write_conversion_status(root,{'status':'incomplete','error_type':'KeyboardInterrupt'})
            old=(root/'conversion-status.json').read_bytes()
            validate_resume_output(root)
            write_conversion_status(root,{'status':'completed'})
            self.assertEqual([p.read_bytes() for p in root.glob('*.preserved-*')],[old])
            with self.assertRaisesRegex(ValueError,'incomplete'):
                validate_resume_output(root)
            write_conversion_status(root,{'status':'incomplete','annotations_sha256':'wrong'})
            with self.assertRaisesRegex(ValueError,'different pinned source'):
                validate_resume_output(root)

    def test_output_lock_prevents_concurrent_converter_and_releases_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'xbd'
            with conversion_lock(root):
                with self.assertRaisesRegex(ValueError,'Another converter'):
                    with conversion_lock(root):pass
            with self.assertRaises(RuntimeError):
                with conversion_lock(root):raise RuntimeError('interrupted')
            with conversion_lock(root):pass
            self.assertFalse(root.exists())

    def test_official_ids_come_from_archive_and_require_complete_pairs(self):
        rows,pixels,arrays,_=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'subset.tgz';path.write_bytes(self.subset(rows,arrays))
            index=subset_index(path,rows,expected_pairs=4)
            self.assertEqual(index['official_ids'],sorted(r['id'] for r in rows))
            self.assertEqual(index['pixel_sha256'],pixels)
            with self.assertRaises(ValueError):subset_index(path,rows,expected_pairs=5)
            with self.assertRaises(ValueError):subset_index(path,rows[:3],expected_pairs=3)

    def test_radiometric_loss_and_non_rgb_tiff_rejected(self):
        for dtype,value in [('int16',-1),('uint16',256),('float32',1.0)]:
            data=io.BytesIO();tifffile.imwrite(data,np.full((1024,1024,3),value,dtype=dtype),photometric='rgb')
            with self.assertRaisesRegex(ValueError,'radiometry'):decode_xbd_tiff(data.getvalue())
        data=io.BytesIO();tifffile.imwrite(data,np.zeros((1024,1024),dtype=np.uint8))
        with self.assertRaises(ValueError):decode_xbd_tiff(data.getvalue())

    def test_official_geotiff_minisblack_three_band_layout(self):
        array=np.full((1024,1024,3),120,dtype=np.int16)
        data=io.BytesIO()
        tifffile.imwrite(data,array,photometric='minisblack',planarconfig='contig',extrasamples=(0,0))
        self.assertTrue(np.array_equal(decode_xbd_tiff(data.getvalue()),array.astype(np.uint8)))

    def test_unsafe_archive_and_missing_images_rejected(self):
        rows,pixels,_,_=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            for i,unsafe in enumerate(('..//escape','/absolute','link')):
                packed=io.BytesIO()
                with tarfile.open(fileobj=packed,mode='w:gz') as archive:
                    member=tarfile.TarInfo(unsafe)
                    if unsafe=='link':member.type=tarfile.SYMTYPE;member.linkname='/etc/passwd'
                    archive.addfile(member)
                with self.assertRaises(ValueError):convert_xbd(io.BytesIO(packed.getvalue()),rows,pixels,Path(tmp)/str(i))
            packed=io.BytesIO()
            with tarfile.open(fileobj=packed,mode='w:gz'):pass
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                convert_xbd(io.BytesIO(packed.getvalue()),rows,pixels,Path(tmp)/'empty')

    def test_stream_verifies_each_part_and_combined_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=[Path(tmp)/str(i) for i in range(2)]
            for path,data in zip(paths,(b'abc',b'def')):path.write_bytes(data)
            hashes=[hashlib.sha1(p.read_bytes()).hexdigest() for p in paths]
            with JoinedParts(paths,hashes) as raw,io.BufferedReader(raw,buffer_size=2) as stream:
                self.assertEqual(stream.read(),b'abcdef')
                self.assertEqual(raw.combined_hash.hexdigest(),hashlib.sha1(b'abcdef').hexdigest())
            with JoinedParts(paths,['0'*40,hashes[1]]) as raw,io.BufferedReader(raw) as stream:
                with self.assertRaisesRegex(ValueError,'SHA1'):stream.read()

    def test_timeout_preserves_partial_directory(self):
        rows,pixels,_,packed=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'xbd'
            with self.assertRaises(TimeoutError):convert_xbd(io.BytesIO(packed),rows,pixels,root,deadline=0)
            self.assertTrue(root.is_dir())

    def test_manual_conversion_cli_end_to_end_synthetic_parts(self):
        from captioning import extract as module
        from types import SimpleNamespace
        rows,_,arrays,packed=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parts=root/'parts';parts.mkdir()
            annotations=root/'annotations.jsonl'
            annotations.write_text('\n'.join(json.dumps({'pre_image':'/home/datasets/'+r['before'],
                'post_image':'/home/datasets/'+r['after'],'change_caption':r['caption']}) for r in rows)+'\n')
            subset=root/'subset.tgz';subset.write_bytes(self.subset(rows,arrays))
            cut=len(packed)//6;specs=[]
            for i,suffix in enumerate('abcdef'):
                block=packed[i*cut:(i+1)*cut] if i<5 else packed[i*cut:]
                (parts/f'xview2_geotiff.tgz.part-a{suffix}').write_bytes(block)
                specs.append((len(block),hashlib.sha1(block).hexdigest()))
            indexer=module.subset_index
            args=['extract','--source','xbd','--parts-dir',str(parts),'--annotations',str(annotations),
                  '--subset-archive',str(subset),'--output',str(root/'xbd')]
            with patch('sys.argv',args),patch.object(module,'XBD_PARTS',specs),\
                 patch.object(module,'XBD_COMBINED_SHA1',hashlib.sha1(packed).hexdigest()),\
                 patch.object(module,'XBD_SUBSET_SHA256',hashlib.sha256(subset.read_bytes()).hexdigest()),\
                 patch.object(module,'ANNOTATIONS_SHA256',hashlib.sha256(annotations.read_bytes()).hexdigest()),\
                 patch.object(module,'subset_index',side_effect=lambda p,r,d:indexer(p,r,d,expected_pairs=4)),\
                 patch.object(module.shutil,'disk_usage',return_value=SimpleNamespace(free=1024**4)),\
                 contextlib.redirect_stdout(io.StringIO()):
                extract_main()
                # Exercise CLI resume, including preservation of partial metadata
                # and detection of a bad combined hash after valid image writes.
                resume=root/'resume'/'xbd';resume.mkdir(parents=True)
                (resume/'conversion-status.json').write_text('{"status":"incomplete"}')
                (resume/'official-test-ids.txt').write_text('partial old IDs')
                first=Path(rows[0]['before']).relative_to('xbd')
                good=resume/first;good.parent.mkdir(parents=True)
                good.write_bytes((root/'xbd'/first).read_bytes())
                old_bytes=good.read_bytes();old_mtime=good.stat().st_mtime_ns
                broken=resume/Path(rows[0]['after']).relative_to('xbd')
                broken.write_bytes(b'cut PNG')
                resumed_args=args[:-1]+[str(resume),'--resume-existing']
                with patch('sys.argv',resumed_args),patch.object(module,'XBD_COMBINED_SHA1','0'*40):
                    with self.assertRaisesRegex(ValueError,'Combined archive SHA1'):
                        extract_main()
                self.assertEqual(json.loads((resume/'conversion-status.json').read_text())['status'],'incomplete')
                self.assertEqual((resume/'official-test-ids.txt').read_text(),'partial old IDs')
                with patch('sys.argv',resumed_args):extract_main()
                resumed=json.loads((resume/'conversion-status.json').read_text())
                self.assertEqual(resumed['status'],'completed')
                self.assertEqual((resumed['reused'],resumed['written'],resumed['repaired']),(8,0,0))
                self.assertEqual((good.read_bytes(),good.stat().st_mtime_ns),(old_bytes,old_mtime))
                self.assertEqual(len(list(resume.glob('conversion-status.json.preserved-*'))),4)
                self.assertEqual([p.read_bytes() for p in broken.parent.glob(broken.name+'.preserved-*')],[b'cut PNG'])
                self.assertEqual([p.read_text() for p in resume.glob('official-test-ids.txt.preserved-*')],['partial old IDs'])
                with patch('sys.argv',resumed_args),contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):extract_main()
            result=json.loads((root/'xbd/conversion-status.json').read_text())
            self.assertEqual(result['status'],'completed')
            self.assertEqual(result['official_images_verified'],8)
            self.assertEqual(len((root/'xbd/official-test-ids.txt').read_text().splitlines()),4)
            self.assertEqual(len(list((root/'xbd').rglob('*.png'))),8)
            self.assertEqual(len(list(root.rglob('*.tif'))),0)


def annotation(caption='A building collapsed.', part=''):
    return {
        'pre_image': '/home/datasets/EBD/EVENT/images/EVENT_000001_pre_disaster' + part + '.png',
        'post_image': '/home/datasets/EBD/EVENT/images/EVENT_000001_post_disaster' + part + '.png',
        'change_caption': caption,
    }

class DatasetTests(unittest.TestCase):
    def setUp(self):
        global torch, DataLoader
        import torch
        from torch.utils.data import DataLoader
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, caption='A building collapsed.'):
        record = dict(normalize_record(annotation(caption)), split='smoke')
        for name, color in (('before', 'red'), ('after', 'blue')):
            path = self.root / record[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (512, 512), color).save(path)
        manifest = self.root / 'manifest.jsonl'
        manifest.write_text(json.dumps(record) + '\n')
        return record, manifest, build_vocab([record])

    def test_original_caption_preserved(self):
        text = '  One road, two buildings; no water.  '
        row = normalize_record(annotation(text))
        self.assertEqual(row['caption'], text)
        self.assertEqual(tokenize(text), ['<START>', 'One', 'road', ',', 'two', 'buildings', ';', 'no', 'water', '<END>'])

    def test_temporal_pair_mismatch_rejected(self):
        row = annotation()
        row['post_image'] = row['post_image'].replace('000001', '000002')
        with self.assertRaises(ValueError):
            normalize_record(row)

    def test_empty_caption_rejected(self):
        with self.assertRaises(ValueError):
            normalize_record(annotation('  '))

    def test_traversal_rejected(self):
        with self.assertRaises(ValueError):
            relative_image_path('/home/datasets/EBD/../../escape.png')
        with self.assertRaises(ValueError):
            resolve_image(self.root, '../escape.png', 'pre')

    def test_duplicate_pair_rejected(self):
        path = self.root / 'annotations.jsonl'
        path.write_text((json.dumps(annotation()) + '\n') * 2)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            read_annotations(path)

    def test_crops_cannot_leak_across_splits(self):
        first = dict(normalize_record(annotation(part='_part1')), split='train')
        second = dict(normalize_record(annotation(part='_part2')), split='test')
        with self.assertRaisesRegex(ValueError, 'Scene shared'):
            validate_splits([first, second])

    def test_explicit_split_required(self):
        with self.assertRaises(ValueError):
            validate_splits([normalize_record(annotation())])

    def test_vocabulary_rejects_validation_data(self):
        record = dict(normalize_record(annotation()), split='val')
        with self.assertRaises(ValueError):
            build_vocab([record])

    def test_loader_matches_seven_field_interface(self):
        record, manifest, vocab = self.fixture()
        dataset = RSCCDataset(manifest, self.root, vocab, 'smoke', 64)
        batch = next(iter(DataLoader(dataset, batch_size=1)))
        self.assertEqual(len(batch), 7)
        self.assertEqual(tuple(batch[0].shape), (1, 3, 256, 256))
        self.assertEqual(tuple(batch[2].shape), (1, 1, 64))
        self.assertEqual(tuple(batch[3].shape), (1, 1, 1))
        self.assertEqual(tuple(batch[4].shape), (1, 64))
        self.assertEqual(batch[5].item(), 5)
        self.assertEqual(batch[4][0, 4].item(), vocab['<END>'])
        self.assertTrue(torch.isfinite(batch[0]).all())
        self.assertGreater(batch[0][0, 0].mean(), batch[1][0, 0].mean())

    def test_long_caption_is_not_silently_truncated(self):
        _, manifest, vocab = self.fixture('word ' * 80)
        with self.assertRaisesRegex(ValueError, 'refusing silent truncation'):
            RSCCDataset(manifest, self.root, vocab, 'smoke', 41)

    def test_missing_images_fail_early(self):
        record, manifest, vocab = self.fixture()
        (self.root / record['after']).unlink()
        with self.assertRaises(FileNotFoundError):
            RSCCDataset(manifest, self.root, vocab, 'smoke', 64)

    def test_converter_directory_layout(self):
        relative = Path('EBD/EVENT/images/example.png')
        target = self.root / 'EBD/EVENT/images_pre/example.png'
        target.parent.mkdir(parents=True)
        target.write_bytes(b'fixture')
        self.assertEqual(resolve_image(self.root, str(relative), 'pre'), target)

    def test_separate_image_roots_reuse_existing_data(self):
        mapping = self.root / 'roots.json'
        linux, external = self.root / 'linux', self.root / 'external'
        before = linux / 'EBD/EVENT/images/pre.png'
        after = external / 'xbd/images-w512-h512/EVENT/images/post.png'
        for target in (before, after):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'existing')
        mapping.write_text(json.dumps({'EBD': 'linux', 'xbd': str(external)}))
        self.assertEqual(resolve_image(mapping, 'EBD/EVENT/images/pre.png', 'pre'), before)
        self.assertEqual(resolve_image(mapping, 'xbd/images-w512-h512/EVENT/images/post.png', 'post'), after)
        with self.assertRaises(ValueError):
            resolve_image(mapping, '../escape.png', 'pre')
        after.parent.rename(after.parent.with_name('disconnected'))
        with self.assertRaises(FileNotFoundError):
            resolve_image(mapping, 'xbd/images-w512-h512/EVENT/images/post.png', 'post')


    def test_audit_counts_long_captions(self):
        result = audit([normalize_record(annotation('word ' * 80))])
        self.assertEqual(result['tokens_max'], 82)
        self.assertEqual(result['exceed_baseline_41_tokens'], 1)
        self.assertFalse(result['official_split_in_annotations'])

def fixture():
    rows = [{'id': str(i), 'scene_id': 'scene' + str(i), 'source': 'EBD', 'event': 'event',
             'before_pixel_sha256': 'a' + str(i), 'after_pixel_sha256': 'b' + str(i)} for i in range(607)]
    previous = [dict(r, split='train' if i < 128 else 'val' if i < 144 else 'test', group_id=r['id'])
                for i, r in enumerate(rows[:160])]
    return rows, previous

def records(count=40):
    return [{'id': f'EBD/event/{i}', 'scene_id': f'event/scene{i}', 'event': f'event{i % 2}',
             'source': 'EBD', 'before_pixel_sha256': f'before{i}', 'after_pixel_sha256': f'after{i}',
             'caption': f'word{i} changed.'} for i in range(count)]

class PreparationTests(unittest.TestCase):
    def test_official_policy_preserves_old_test_without_random_xbd_test(self):
        rows,previous=fixture()
        output=assign_full_splits(rows,previous,{'200'},policy='official')
        old_test={r['id'] for r in previous if r['split']=='test'}
        self.assertEqual({r['id'] for r in output if r['split']=='test'},old_test|{'200'})
        self.assertEqual({r['id'] for r in output if r['official_test']},{'200'})
        for old in previous:
            self.assertEqual(next(r['split'] for r in output if r['id']==old['id']),old['split'])
        assert_disjoint(output)

    def test_official_policy_holds_identical_pixels_out_of_training(self):
        rows,_=fixture();rows[201]['before_pixel_sha256']=rows[200]['after_pixel_sha256']
        output={r['id']:r for r in assign_full_splits(rows,[],{'200'},policy='official')}
        self.assertEqual(output['201']['split'],'test')
        self.assertFalse(output['201']['official_test'])

    def test_derived_configs_bind_hash_counts_prompt_and_official_test(self):
        from captioning.prepare import bound_model_configs
        from captioning import qwen
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'manifest.jsonl').write_text('synthetic manifest')
            audit={'splits':{'train':20,'val':4,'test':6},'official_test_pairs':4}
            bound_model_configs(root,root/'roots.json',audit)
            configs=[qwen.configuration(root/f'{name}-config.json') for name in ('qwen','rsccm')]
            for config in configs:
                self.assertEqual(config['manifest_sha256'],qwen.digest(root/'manifest.jsonl'))
                self.assertEqual(config['expected_counts'],audit['splits'])
                self.assertEqual(config['test_set'],'official')
                self.assertEqual(config['expected_test_pairs'],4)
                self.assertEqual(config['metrics_config'],str(root/'chg2cap-config.json'))
            for field in ('prompt','image_size','max_pixels','max_new_tokens','repetition_penalty'):
                self.assertEqual(configs[0][field],configs[1][field])
            self.assertEqual(configs[0]['image_size'],512)
    def test_full_preparation_preserves_old_and_official_groups(self):
        rows, previous = fixture()
        rows[201]['before_pixel_sha256'] = rows[200]['before_pixel_sha256']
        output = {r['id']: r for r in assign_full_splits(rows, previous, {'200'})}
        self.assertEqual(output['200']['split'], 'test')
        self.assertEqual(output['201']['split'], 'test')
        for row in previous:
            self.assertEqual(row['split'], output[row['id']]['split'])

    def test_full_official_test_cannot_overlap_old_training(self):
        rows, previous = fixture()
        with self.assertRaises(ValueError):
            assign_full_splits(rows, previous, {'0'})

    def test_full_unknown_test_id_fails(self):
        rows, previous = fixture()
        with self.assertRaises(ValueError):
            assign_full_splits(rows, previous, {'unknown'})

    def test_identical_pixels_grouped_even_across_temporal_roles(self):
        rows = records()
        rows[1]['after_pixel_sha256'] = rows[0]['before_pixel_sha256']
        rows[2]['scene_id'] = rows[1]['scene_id']
        groups = group_records(rows)
        self.assertTrue(any({r['id'] for r in g} == {'EBD/event/0', 'EBD/event/1', 'EBD/event/2'} for g in groups))
        split = assign_full_splits(rows, [], set())
        affected = [r['split'] for r in split if r['id'] in {'EBD/event/0', 'EBD/event/1', 'EBD/event/2'}]
        self.assertEqual(len(set(affected)), 1)

    def test_vocab_has_no_validation_or_test_words(self):
        rows = assign_full_splits(records(), [], set())
        train = [r for r in rows if r['split'] == 'train']
        vocab = build_vocab(train)
        for r in rows:
            unique = tokenize(r['caption'])[1]
            self.assertEqual(unique in vocab, r['split'] == 'train')

    def test_splits_deterministic_and_input_order_independent(self):
        rows, previous = fixture()
        self.assertEqual(assign_full_splits(rows, previous, set()),
                         assign_full_splits(rows[::-1], previous[::-1], set()))
        assert_disjoint(assign_full_splits(rows, previous, set()))

    def test_conflicting_pixel_groups_rejected(self):
        rows, previous = fixture()
        rows[130]['before_pixel_sha256'] = rows[0]['after_pixel_sha256']
        with self.assertRaises(ValueError):
            assign_full_splits(rows, previous, set())


if __name__ == '__main__':
    unittest.main()
