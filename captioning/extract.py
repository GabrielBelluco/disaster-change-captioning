"""Manual EBD extraction or xBD GeoTIFF conversion from downloaded parts.

EBD verifies pinned SHA256; xBD verifies each part/combined SHA1 while streaming.
Only annotated images are written. xBD can explicitly resume an incomplete
conversion: verify existing pixels, preserve damaged files, write missing crops.
Original archives and GeoTIFF metadata remain preserved.
"""

import argparse
from contextlib import contextmanager
from collections import Counter
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
import time
import uuid
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.RSCC.rscc import read_annotations, sha256_file
ANNOTATIONS_SHA256 = '96be5cd62f51910caabee011e00ce973fd817dbd256adb338cca154a7924421e'

PARTS = [
    (3221225472, '676ee1d5c3947fd5d29e899770a4ef6c1a9e67f614c49ed901193a267fe85d17'),
    (3221225472, 'd37bf9b771eab3aef84b260829f37a0e58f933954d48aed64dabbf59efc1eb68'),
    (3221225472, '1e2a7b8a94446665063352dd809e3f0c52f8519094e7e1e67d46dcae420f32ee'),
    (3221225472, 'be99d6be9db082fe18b90e9db5c4efd6b1e893b47ec05b9a82c20af4fc8b111e'),
    (1603907790, 'e2f1e3b4db703679ae8e7861e8f8c8700bb0accf6fb5667713771a252d50e941'),
]

# Official xView2 checksums, not authenticated/expiring download URLs.
XBD_PARTS = [
    (10485760000, '881ed94d1060c91e64c8eae438dfce492a21d9a9'),
    (10485760000, '4064dddc9aa05f786a3a6f70dd4ca86d79dd9e3a'),
    (10485760000, '0cfdf761e6f77ac5c423d9fb0927c3f8f8ac43da'),
    (10485760000, '44a39a7c4a80d386fb71ced95caee040126bb405'),
    (10485760000, '7fb96fac1d009b6a213d4efef2fbf5f1a475a554'),
    (2511244445, '2ccbd04c4b2e27f8d948de734f661ec0c9d81152'),
]
XBD_COMBINED_SHA1 = '6eae3baddf86796c15638682a6432e3e6223cb39'
XBD_SUBSET_SHA256 = '9a00da13be8cd753d3ecce0208c7982d4ceb288f31c1181966993b8f565e3552'
# Verified against published subset pixels, not the conflicting converter loop.
QUADRANTS = {1: (0, 0), 2: (512, 0), 3: (0, 512), 4: (512, 512)}


class JoinedParts(io.RawIOBase):
    def __init__(self, paths, sha1_checksums=None):
        self.paths = iter(paths)
        self.current = None
        self.checksums = sha1_checksums
        self.part_index = 0
        self.part_hash = None
        self.combined_hash = hashlib.sha1()
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        filled = 0
        while filled < len(buffer):
            if self.current is None:
                path = next(self.paths, None)
                if path is None:
                    break
                self.current = Path(path).open('rb')
                self.part_hash = hashlib.sha1()
                self.part_index += 1
            data = self.current.read(len(buffer) - filled)
            if not data:
                self.current.close()
                self.current = None
                if self.checksums and self.part_hash.hexdigest() != self.checksums[self.part_index - 1]:
                    raise ValueError(f'Archive part {self.part_index} SHA1 mismatch')
                continue
            self.part_hash.update(data)
            self.combined_hash.update(data)
            self.bytes_read += len(data)
            buffer[filled:filled + len(data)] = data
            filled += len(data)
        return filled

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def extract_allowed(stream, allowed, root):
    from PIL import Image
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    seen = set()
    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
        for member in archive:
            if member.name not in allowed:
                continue
            if not member.isfile() or member.name in seen or not 0 < member.size <= 4 * 1024 * 1024:
                raise ValueError('Invalid/duplicate annotated archive member')
            target = (root / member.name).resolve()
            if not target.is_relative_to(root):
                raise ValueError('Unsafe output path')
            data = archive.extractfile(member).read()
            if len(data) != member.size:
                raise ValueError('Incomplete image')
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if image.mode != 'RGB' or image.size != (512, 512):
                    raise ValueError('Expected 512x512 RGB: ' + member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as destination:
                destination.write(data)
            seen.add(member.name)
    if seen != set(allowed):
        raise ValueError(f'Archive lacks {len(set(allowed) - seen)} annotated images; not ready for training')
    return len(seen)


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('Processing budget reached; partial outputs preserved')


def safe_member(member):
    path = PurePosixPath(member.name)
    if path.is_absolute() or '..' in path.parts or member.issym() or member.islnk():
        raise ValueError('Unsafe archive member: ' + member.name)
    return path


def subset_index(path, rows, deadline=float('inf'), expected_pairs=988):
    """Identify official IDs and pixels from the archive, never by sorted selection.

    Store hashes, not 1.5 GB of decoded PNGs. Captions never influence membership.
    The CLI additionally verifies the pinned archive and annotations checksums.
    """
    from PIL import Image
    allowed = {(r['event'], PurePosixPath(r[field]).name): (r, field)
               for r in rows for field in ('before', 'after')}
    pixels, phases, scenes = {}, {}, set()
    with tarfile.open(path, mode='r|gz') as archive:
        for member in archive:
            check_deadline(deadline)
            p = safe_member(member)
            if p.suffix.lower() != '.png':
                continue
            if len(p.parts) != 4 or p.parts[0] != 'xbd_subset' or p.parts[2] != 'images':
                raise ValueError('Unexpected subset PNG path: ' + member.name)
            row_field = allowed.get((p.parts[1], p.name))
            if row_field is None or not member.isfile() or not 0 < member.size <= 4 * 1024**2:
                raise ValueError('Unknown/invalid subset image: ' + member.name)
            row, field = row_field
            relative = row[field]
            if relative in pixels:
                raise ValueError('Duplicate subset image: ' + member.name)
            with Image.open(io.BytesIO(archive.extractfile(member).read())) as image:
                image.load()
                if image.mode != 'RGB' or image.size != (512, 512):
                    raise ValueError('Subset must contain 512x512 RGB')
                pixels[relative] = hashlib.sha256(image.tobytes()).hexdigest()
            phases.setdefault(row['id'], set()).add(field)
            scenes.add(row['scene_id'])
    if len(phases) != expected_pairs or any(fields != {'before', 'after'} for fields in phases.values()):
        raise ValueError('Incomplete or unexpected official subset pair count')
    ids = sorted(phases)
    if expected_pairs == 988:
        selected = [r for r in rows if r['id'] in phases]
        counts = Counter(r['event'] for r in selected)
        scene_counts = Counter(r['scene_id'] for r in selected)
        if len(scenes) != 247 or len(counts) != 19 or set(counts.values()) != {52} or set(scene_counts.values()) != {4}:
            raise ValueError('Official subset event/scene coverage differs from published archive')
    return {'official_ids': ids, 'pixel_sha256': pixels,
            'pairs': len(ids), 'images': len(pixels), 'scenes': len(scenes)}


def decode_xbd_tiff(data):
    """No radiometric stretch or wrapping: int16 values must already be RGB 0..255."""
    import numpy as np
    import tifffile
    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        if len(tif.pages) != 1 or tif.pages[0].shape not in ((1024, 1024, 3), (3, 1024, 1024)):
            raise ValueError('Expected one 1024x1024 three-band GeoTIFF')
        page=tif.pages[0]
        # Official xBD GeoTIFFs use MINISBLACK + two unspecified extra bands,
        # not necessarily the RGB photometric tag. Preserve all three bands in
        # their published order; the official PNG pixel hashes verify this order.
        if (int(page.photometric) not in (1,2) or page.samplesperpixel != 3 or
                any(int(sample) != 0 for sample in page.extrasamples)):
            raise ValueError('Expected three published color bands, without alpha/palette')
        array = tif.asarray()
    if array.dtype.kind not in 'iu' or array.min() < 0 or array.max() > 255:
        raise ValueError('GeoTIFF conversion would lose radiometry; refusing uint8 wrap/normalization')
    if array.shape == (3, 1024, 1024):
        array = array.transpose(1, 2, 0)
    return array.astype(np.uint8)


def preserve_file(path):
    """Recoverable sibling backup; never remove an existing image or report."""
    backup = path.with_name(path.name + '.preserved-' + uuid.uuid4().hex)
    path.rename(backup)
    return backup


def validate_resume_output(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Resume requires an existing real directory, not a symlink')
    status_path = root / 'conversion-status.json'
    if status_path.is_symlink() or not status_path.is_file():
        raise ValueError('Resume requires conversion-status.json from an incomplete conversion')
    status = json.loads(status_path.read_text())
    if status.get('status') != 'incomplete':
        raise ValueError('Resume is allowed only for an incomplete conversion, never a completed dataset')
    for key, expected in (('annotations_sha256', ANNOTATIONS_SHA256),
                          ('subset_sha256', XBD_SUBSET_SHA256)):
        if key in status and status[key] != expected:
            raise ValueError('Resume status belongs to a different pinned source: ' + key)


@contextmanager
def conversion_lock(root):
    """Linux advisory lock released by the OS even after an interrupted process.

    Keep the small lock file: unlinking it could let concurrent converters lock
    different inodes. This lock is outside the dataset, so a new output stays new.
    """
    import fcntl
    lock_path = root.parent / ('.' + root.name + '-conversion.lock')
    if lock_path.is_symlink():
        raise ValueError('Refusing a symlink conversion lock')
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another converter is using this output directory') from error
        yield


def save_crop(image, target, pixel_hash, resume):
    """Return reused/written/repaired, comparing against the actual source crop.

    A readable RGB PNG alone is insufficient: its pixels must match the TIFF.
    Interrupted saves leave a uniquely named .pending file, not a partial PNG.
    Repairs retain the previous bytes in a .preserved sibling for inspection.
    """
    from PIL import Image, UnidentifiedImageError
    if target.is_symlink():
        raise ValueError('Refusing a symlink crop output: ' + str(target))
    existed = target.exists()
    if existed:
        if not resume:
            raise FileExistsError(target)
        if not target.is_file():
            raise ValueError('Existing crop output is not a regular file')
        try:
            with Image.open(target) as current:
                current.load()
                if (current.mode == 'RGB' and current.size == (512, 512) and
                        hashlib.sha256(current.tobytes()).hexdigest() == pixel_hash):
                    return 'reused'
        except (OSError, UnidentifiedImageError, SyntaxError, ValueError):
            pass  # Source pixels will replace it only after a recoverable backup.
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(target.name + '.pending-' + uuid.uuid4().hex)
    with pending.open('xb') as destination:
        image.save(destination, format='PNG')
        destination.flush()
    if existed:
        preserve_file(target)
    elif target.exists() or target.is_symlink():
        raise FileExistsError('Crop appeared during conversion: ' + str(target))
    # Same-directory rename publishes a fully saved PNG, under the CLI lock.
    pending.rename(target)
    return 'repaired' if existed else 'written'


def convert_xbd(stream, rows, reference_pixels, root, deadline=float('inf'), resume=False):
    """Stream from the start even on resume (gzip has no scene seek index).

    Resume saves compression/writes, not archive reading. Recheck all existing
    pixels and all official crops; do not trust the earlier partial status.
    """
    from PIL import Image
    root = Path(root).absolute()
    if root.is_symlink():
        raise ValueError('Refusing a symlink output directory')
    root = root.resolve()
    wanted = {}
    for row in rows:
        for field in ('before', 'after'):
            relative = PurePosixPath(row[field])
            match = re.fullmatch(r'(.+)_(pre|post)_disaster_part([1-4])\.png', relative.name)
            if (not match or relative.parts[0] != 'xbd' or '..' in relative.parts or
                    relative.is_absolute() or relative.parts[1] != 'images-w512-h512'):
                raise ValueError('Unsupported annotated xBD crop path')
            original = f'{match[1]}_{match[2]}_disaster.tif'
            wanted.setdefault((row['event'], original), []).append((row[field], int(match[3])))
    targets = {r[field] for r in rows for field in ('before', 'after')}
    if not set(reference_pixels) <= targets:
        raise ValueError('Subset pixels outside annotated conversion scope')
    if resume:
        if not root.is_dir():
            raise ValueError('Resume requires an existing directory')
    else:
        root.mkdir(parents=True, exist_ok=False)
    seen, matched, originals = set(), set(), set()
    counts = {'reused': 0, 'written': 0, 'repaired': 0}
    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
        for member in archive:
            check_deadline(deadline)
            p = safe_member(member)
            if p.suffix.lower() != '.tif':
                continue
            if len(p.parts) != 4 or p.parts[0] != 'geotiffs' or p.parts[1] not in ('hold','test','tier1','tier3') or p.parts[2] != 'images':
                raise ValueError('Unexpected GeoTIFF path: ' + member.name)
            event = p.name.split('_')[0]
            key = (event, p.name)
            crops = wanted.get(key)
            if not crops:
                continue
            if key in originals or not member.isfile() or not 0 < member.size <= 8 * 1024**2:
                raise ValueError('Duplicate/invalid annotated GeoTIFF: ' + member.name)
            array = decode_xbd_tiff(archive.extractfile(member).read())
            originals.add(key)
            for relative, part in crops:
                check_deadline(deadline)
                x, y = QUADRANTS[part]
                image = Image.fromarray(array[y:y+512, x:x+512])
                pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
                if relative in reference_pixels:
                    if pixel_hash != reference_pixels[relative]:
                        raise ValueError('Official crop pixels disagree; check quadrant/radiometry: ' + relative)
                    matched.add(relative)
                target = root / PurePosixPath(relative).relative_to('xbd')
                if any(p.is_symlink() for p in (target, *target.parents) if p != root and p.is_relative_to(root)):
                    raise ValueError('Refusing symlink in crop output path')
                if not target.resolve().is_relative_to(root) or relative in seen:
                    raise ValueError('Unsafe/duplicate crop output')
                counts[save_crop(image, target, pixel_hash, resume)] += 1
                seen.add(relative)
            if len(originals) % 250 == 0:
                print(json.dumps({'converted_originals': len(originals), 'pngs': len(seen), **counts}), flush=True)
    if seen != targets or matched != set(reference_pixels):
        raise ValueError(f'Incomplete conversion: missing {len(targets-seen)} PNGs, {len(set(reference_pixels)-matched)} official checks')
    result = {'images': len(seen), 'originals': len(originals), 'official_images_verified': len(matched)}
    if resume:
        result.update(counts)
    return result


def write_index(output, index, provenance):
    with (output / 'official-test-ids.txt').open('x') as stream:
        stream.write('\n'.join(index['official_ids']) + '\n')
    report = dict(provenance, pairs=index['pairs'], images=index['images'], scenes=index['scenes'],
                  official_test_ids_sha256=sha256_file(output/'official-test-ids.txt'),
                  pixel_sha256=index['pixel_sha256'])
    with (output / 'official-test-provenance.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    return report


def write_conversion_status(output, status):
    path = output / 'conversion-status.json'
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError('Refusing unsafe conversion status path')
    pending = path.with_name(path.name + '.pending-' + uuid.uuid4().hex)
    with pending.open('x') as stream:
        json.dump(status, stream, indent=2)
    if path.exists():
        # Copy this tiny report before atomic replacement: a signal must not
        # leave the canonical status absent between a backup rename and publish.
        backup = path.with_name(path.name + '.preserved-' + uuid.uuid4().hex)
        with backup.open('xb') as destination:
            destination.write(path.read_bytes())
    pending.replace(path)


def run_xbd_conversion(args, rows, index, provenance, paths, deadline, started):
    """Called only under the output lock; success requires final archive hashes."""
    if args.resume_existing:
        # Recheck under the lock; another process may have completed meanwhile.
        validate_resume_output(args.output)
        write_conversion_status(args.output, {'status': 'incomplete',
            'phase': 'resume_in_progress', 'partial_files_preserved': True,
            'annotations_sha256': ANNOTATIONS_SHA256, 'subset_sha256': XBD_SUBSET_SHA256})
    try:
        with JoinedParts(paths, [sha for _, sha in XBD_PARTS]) as raw, io.BufferedReader(raw) as stream:
            converted = convert_xbd(stream, rows, index['pixel_sha256'], args.output, deadline,
                                    resume=args.resume_existing)
            # Consume gzip/tar trailing bytes: validate all six parts and combined SHA1.
            while stream.read(1024 * 1024):
                check_deadline(deadline)
            if raw.combined_hash.hexdigest() != XBD_COMBINED_SHA1:
                raise ValueError('Combined archive SHA1 mismatch')
        # An interruption in metadata writing can leave partial reports. Preserve
        # them before rebuilding from this fully verified attempt, never reuse them.
        if args.resume_existing:
            for name in ('official-test-ids.txt', 'official-test-provenance.json'):
                path = args.output / name
                if path.is_symlink() or (path.exists() and not path.is_file()):
                    raise ValueError('Unsafe existing index file: ' + name)
                if path.exists():
                    preserve_file(path)
        write_index(args.output,index,provenance)
        status = dict(status='completed', **converted, combined_sha1=XBD_COMBINED_SHA1,
                      annotations_sha256=ANNOTATIONS_SHA256, quadrants=QUADRANTS,
                      subset_sha256=XBD_SUBSET_SHA256, original_copies_created=False,
                      resumed=args.resume_existing,
                      max_seconds=args.max_seconds,wall_seconds=time.monotonic()-started,
                      budget_scope='Soft budget checked between files/chunks; one operation can overrun.')
    except BaseException as error:
        if args.output.is_dir():
            write_conversion_status(args.output, {'status':'incomplete','error_type':type(error).__name__,
                'detail':str(error),'partial_files_preserved':True,'resumed':args.resume_existing})
        raise
    write_conversion_status(args.output, status)
    print(json.dumps(status,indent=2),flush=True)


def xbd_main(args, rows, deadline):
    started=time.monotonic()
    paths = [args.parts_dir / f'xview2_geotiff.tgz.part-a{s}' for s in 'abcdef']
    for path, (size, _) in zip(paths, XBD_PARTS):
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError('Missing/incomplete archive part: ' + str(path))
    if args.dry_run:
        print(json.dumps({'source':'xbd','parts': [str(p) for p in paths],
            'output':str(args.output), 'subset_index_only':args.subset_index_only,
            'resume_existing':args.resume_existing,
            'seconds':args.max_seconds,'png_pixel_bytes_upper_bound':44136*2*512*512*3,
            'new_original_or_combined_copies':False,'no_execution':True},indent=2))
        return
    if not args.subset_archive:
        raise ValueError('xBD requires --subset-archive from the authors')
    if sha256_file(args.subset_archive) != XBD_SUBSET_SHA256:
        raise ValueError('Unexpected official subset archive checksum')
    index = subset_index(args.subset_archive, rows, deadline)
    provenance = {'status':'completed','subset_sha256':XBD_SUBSET_SHA256,
                  'annotations_sha256':ANNOTATIONS_SHA256,'membership':'Published archive PNG IDs, not sorted first-N',
                  'quadrants':QUADRANTS,'claims_caption_correctness':False}
    if args.subset_index_only:
        args.output.mkdir(parents=True, exist_ok=False)
        write_index(args.output,index,provenance)
        print(json.dumps({'status':'completed','indexed_pairs':index['pairs'],'conversion':False}),flush=True)
        return
    if args.output.name != 'xbd':
        raise ValueError('Conversion output must be named xbd inside the configured image root')
    if shutil.disk_usage(args.output.parent).free < 80 * 1024**3:
        raise ValueError('Reserve at least 80 GiB free for PNGs and processing margin')
    import tifffile  # fail before output creation if this dependency is absent
    with conversion_lock(args.output):
        run_xbd_conversion(args, rows, index, provenance, paths, deadline, started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parts-dir', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', choices=['EBD','xbd'], default='EBD')
    parser.add_argument('--subset-archive', type=Path)
    parser.add_argument('--subset-index-only', action='store_true', help='Identify official xBD IDs/pixels without converting GeoTIFFs')
    parser.add_argument('--resume-existing', action='store_true',
                        help='xBD only: verify/reuse an incomplete output; preserve damaged files before repair')
    parser.add_argument('--max-seconds', type=int, default=7200, help='Soft processing budget; partial outputs preserved')
    parser.add_argument('--dry-run', action='store_true', help='Plan only; no hashing/decoding/writing large archives')
    args = parser.parse_args()
    if args.resume_existing:
        if args.source != 'xbd' or args.subset_index_only:
            parser.error('--resume-existing requires xBD conversion, not EBD/subset-index-only')
        try:
            validate_resume_output(args.output)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    elif args.output.exists() or args.output.is_symlink():
        parser.error('Output must be a new directory, separate from pilot images')
    if args.max_seconds < 60:
        parser.error('Processing budget must be at least 60 seconds')
    deadline = time.monotonic() + args.max_seconds
    if args.dry_run:
        if args.source == 'xbd':
            xbd_main(args, [], deadline)
        else:
            print(json.dumps({'source':'EBD','output':str(args.output),'no_execution':True}))
        return
    if sha256_file(args.annotations) != ANNOTATIONS_SHA256:
        parser.error('Unexpected annotation revision')
    records = [r for r in read_annotations(args.annotations) if r['source'] == args.source]
    if args.source == 'xbd':
        xbd_main(args, records, deadline)
        return
    if args.subset_archive or args.subset_index_only:
        parser.error('Subset options are xBD-only')
    paths = [args.parts_dir / f'EBD.tar.gz-part-{i}' for i in range(5)]
    for path, (size, digest) in zip(paths, PARTS):
        if not path.is_file() or path.stat().st_size != size or sha256_file(path) != digest:
            parser.error('Missing/incomplete/wrong archive part: ' + str(path))
        print('Verified:', path.name, flush=True)
    allowed = {r[k] for r in records for k in ('before', 'after')}
    with io.BufferedReader(JoinedParts(paths)) as stream:
        count = extract_allowed(stream, allowed, args.output)
    print('Extracted annotated PNGs:', count, '; pairs:', len(records))


if __name__ == '__main__':
    main()
