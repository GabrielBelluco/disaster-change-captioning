"""Generate one caption with an original, SHA-256 verified research checkpoint."""

import argparse
import json
from pathlib import Path

from data.RSCC.rscc import IMAGENET_MEAN, IMAGENET_STD, SPECIAL_TOKENS, rgb_tensor, sha256_file


MODEL_INDEX = Path(__file__).resolve().parent / 'checkpoints' / 'artifacts.json'


def predict(before, after, checkpoint, *, variant='ep19', device='auto', vocab_path=None):
    """Return the English greedy caption for a single before/after RGB pair."""
    import torch

    from model.model_decoder import DecoderTransformer
    from model.model_encoder import AttentiveEncoder, Encoder

    spec = json.loads(MODEL_INDEX.read_text(encoding='utf-8'))[variant]
    checkpoint = Path(checkpoint)
    if checkpoint.stat().st_size != spec['bytes'] or sha256_file(checkpoint) != spec['sha256']:
        raise ValueError(f'Checkpoint does not match the recorded SHA-256 for {variant}')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('PyTorch does not detect an accessible CUDA or ROCm GPU')

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image_size = spec['image_size']
    images = [((rgb_tensor(path, image_size) - mean) / std).unsqueeze(0).to(device)
              for path in (before, after)]

    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    vocab = state['vocab']
    config = state['config']
    if (state['epoch'], len(vocab), config['max_length']) != (
            spec['epoch'], spec['vocab_size'], spec['max_length']):
        raise ValueError('Checkpoint metadata differs from the recorded research model')
    if (any(vocab.get(token) != index for token, index in SPECIAL_TOKENS.items())
            or sorted(vocab.values()) != list(range(len(vocab)))):
        raise ValueError('Invalid vocabulary in checkpoint')
    if vocab_path is not None and (sha256_file(vocab_path) != spec['vocab_sha256']
                                  or json.loads(Path(vocab_path).read_text()) != vocab):
        raise ValueError('Standalone vocabulary does not match the checkpoint')

    encoder = Encoder('resnet101', pretrained=False)
    attentive = AttentiveEncoder(3, [16, 16, 2048], 8, 512, 2048, .1)
    decoder = DecoderTransformer(2048, 2048, len(vocab), spec['max_length'], vocab, 8, 1, .1)
    for module, key in ((encoder, 'encoder_dict'), (attentive, 'encoder_trans_dict'),
                        (decoder, 'decoder_dict')):
        module.load_state_dict(state[key], strict=True)
        module.requires_grad_(False).eval().to(device)
    del state

    decoder.max_lengths = spec['generation_limit']
    with torch.inference_mode():
        features = attentive(*encoder(*images))
        tokens = decoder.sample(*features, k=1)
    id_to_word = {index: token for token, index in vocab.items()}
    ignored = {vocab[token] for token in ('<NULL>', '<START>', '<END>')}
    return ' '.join(id_to_word[token] for token in tokens if token not in ignored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--variant', choices=('ep19', 'ep14'), default='ep19')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--vocab', type=Path, help='Optional standalone vocabulary to verify')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    try:
        import torch

        torch.set_num_threads(args.threads)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        caption = predict(args.before, args.after, args.checkpoint, variant=args.variant,
                          device=args.device, vocab_path=args.vocab)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(caption)


if __name__ == '__main__':
    main()
