"""Render a private per-World log or retained tail, preserving the raw evidence."""
import argparse
import hashlib
import json
from pathlib import Path


def _chunks(paths, chunk_size):
    for path in paths:
        with path.open('rb') as inp:
            while chunk := inp.read(chunk_size):
                yield chunk
    yield b''


def _possible_leading_marker_suffix(paths, prefix, marker_len):
    # A suffix can be as short as the final NUL and may also be ordinary
    # application data. Preserve its exact bytes separately in the view receipt.
    sample = bytearray()
    for path in paths:
        with path.open('rb') as file:
            sample.extend(file.read(marker_len - len(sample)))
        if len(sample) == marker_len:
            break
    hexdigits = b'0123456789abcdef'
    if (len(sample) == marker_len and sample.startswith(prefix) and sample[-1] == 0
            and all(c in hexdigits for c in sample[len(prefix):-1])):
        return b''  # An aligned complete marker is handled by the normal renderer.
    length = sample.find(0) + 1
    if not 0 < length < marker_len:
        return b''
    fixed = prefix[marker_len - length:]
    suffix = sample[:length - 1]
    if suffix.startswith(fixed) and all(c in hexdigits for c in suffix[len(fixed):]):
        return bytes(sample[:length])
    return b''


def render(source, target, token, chunk_size=65536, *, previous=None, truncated_start=False):
    prefix = b'\x00RLG:' + token.encode('ascii') + b':'
    marker_len = len(prefix) + 16 + 1
    carry = b''
    raw_hash, clean_hash = hashlib.sha256(), hashlib.sha256()
    count = 0
    paths = [source] if previous is None else [previous, source]
    leading = _possible_leading_marker_suffix(paths, prefix, marker_len) if truncated_start else b''
    to_skip = len(leading)
    with target.open('xb') as out:
        for chunk in _chunks(paths, chunk_size):
            raw_hash.update(chunk)
            eof = not chunk
            if to_skip:
                skipped = min(to_skip, len(chunk))
                chunk = chunk[skipped:]
                to_skip -= skipped
            carry += chunk
            cursor = 0
            while True:
                pos = carry.find(prefix, cursor)
                if pos < 0:
                    break
                if len(carry) - pos < marker_len:
                    break
                seq = carry[pos + len(prefix):pos + marker_len - 1]
                if carry[pos + marker_len - 1] == 0 and all(x in b'0123456789abcdef' for x in seq):
                    piece = carry[cursor:pos]
                    out.write(piece)
                    clean_hash.update(piece)
                    count += 1
                    cursor = pos + marker_len
                else:
                    # Preserve a near-match byte-for-byte.
                    piece = carry[cursor:pos + 1]
                    out.write(piece)
                    clean_hash.update(piece)
                    cursor = pos + 1
            keep = 0 if eof else marker_len - 1
            boundary = max(cursor, len(carry) - keep)
            piece = carry[cursor:boundary]
            out.write(piece)
            clean_hash.update(piece)
            carry = carry[boundary:]
            if eof:
                break
    result = {'raw_sha256': raw_hash.hexdigest(), 'view_sha256': clean_hash.hexdigest(),
              'removed_fence_markers': count}
    if truncated_start:
        result['possible_leading_fence_suffix_hex'] = leading.hex()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('world_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.world_dir / 'monitor.json').read_text())
    token = metadata['fence_token']
    if len(token) != 32 or any(c not in '0123456789abcdef' for c in token):
        raise ValueError('invalid fence token in monitor receipt')
    rolling = metadata.get('retention') == 'rolling'
    names = ('stdout', 'stderr')
    paths = {name: [args.world_dir / f'{name}.log'] for name in names}
    recovered = set()
    if rolling:
        ranges = metadata.get('retained_ranges')
        if not isinstance(ranges, dict) or any(name not in ranges for name in names):
            raise ValueError('rolling monitor receipt lacks finalized ranges for both streams')
        for name in names:
            offsets = ranges[name]
            current = args.world_dir / f'{name}.tail.current'
            previous = args.world_dir / f'{name}.tail.previous'
            segments = []
            if offsets['previous_bytes']:
                if previous.stat().st_size != offsets['previous_bytes']:
                    raise ValueError(f'{name} previous tail size does not match final receipt')
                segments.append(previous)
            try:
                length = current.stat().st_size
            except FileNotFoundError:
                if not (segments and offsets['current_bytes'] == 0
                        and metadata.get('writer_alive') is False
                        and metadata.get('reader_alive') is False
                        and metadata.get('stream_integrity_complete') is False
                        and metadata.get('failure')):
                    raise
                recovered.add(name)
            else:
                if length != offsets['current_bytes']:
                    raise ValueError(f'{name} current tail size does not match final receipt')
                segments.append(current)
            paths[name] = segments
    args.output_dir.mkdir()  # All requested rolling segments have been checked.
    result = {}
    for name, segments in paths.items():
        offsets = metadata['retained_ranges'][name] if rolling else {}
        result[name] = render(segments[-1], args.output_dir / f'{name}.log', token,
                              previous=segments[0] if len(segments) == 2 else None,
                              truncated_start=rolling and offsets['start_offset'] != 0)
        if rolling:
            if name in recovered:
                result[name]['absent_zero_byte_current'] = True
            result[name]['source_range'] = (None if offsets['start_offset'] is None else
                                            [offsets['start_offset'], offsets['end_offset']])
            if 'first_queue_gap_offset' in offsets:
                result[name]['first_queue_gap_offset'] = offsets['first_queue_gap_offset']
    (args.output_dir / 'view.json').write_text(json.dumps({
        'kind': 'derived_rolling_tail' if rolling else 'derived_marker_free_view',
        'streams': result,
        **({'source_monitor_failed': metadata['failure'] is not None,
            'source_stream_integrity_complete': metadata['stream_integrity_complete'],
            'full_raw_history_available': metadata['full_raw_history_available']} if rolling else {}),
        'note': ('Complete matching fences removed. A truncated stream can start within a line. '
                 'Any possible leading fence suffix is preserved separately as hex and can also '
                 'be ordinary application bytes.' if rolling else
                 'Raw World logs are unchanged and remain authoritative.')}, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
