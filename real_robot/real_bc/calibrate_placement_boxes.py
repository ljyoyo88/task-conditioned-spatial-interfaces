"""Camera-only capture, full-resolution box picker, and immutable box declarations."""
import argparse
import base64
import json
from pathlib import Path

from PIL import Image

from .io_utils import file_sha256, read_json, write_json
from .perception_gate import utc_now
from .perception_prep import validate_box
from .placement_boxes import SCHEMA


def picker(image, output):
    if output.exists():
        raise FileExistsError(output)
    with Image.open(image) as im:
        width, height = im.size
        if im.format != 'PNG':
            raise ValueError('picker needs original full-frame PNG')
    data = base64.b64encode(image.read_bytes()).decode()
    html = '''<!doctype html><meta charset="utf-8"><title>Target prompt calibration</title>
<style>body{font:18px sans-serif;background:#eee}canvas{max-width:100%;cursor:crosshair;touch-action:none}pre{font-size:24px}</style>
<p>Drag a tight rectangle around the upright carton, including all of it. Exclude the table/shadow. Coordinates are full-image pixels (not CSS pixels). No inference or robot control.</p>
<pre id="result">Drag to select</pre><canvas id="c"></canvas>
<script>
const c=document.querySelector('#c'),x=c.getContext('2d'),im=new Image();let start=null;
im.onload=()=>{c.width=im.width;c.height=im.height;x.drawImage(im,0,0)};
im.src='data:image/png;base64,IMAGE_DATA';
function pos(e){let r=c.getBoundingClientRect();return [Math.max(0,Math.min(c.width,Math.round((e.clientX-r.left)*c.width/r.width))),Math.max(0,Math.min(c.height,Math.round((e.clientY-r.top)*c.height/r.height)))]}
c.onpointerdown=e=>{start=pos(e);c.setPointerCapture(e.pointerId)};
c.onpointermove=e=>{let p=pos(e);if(!start){document.querySelector('#result').textContent='pixel '+p;return};let b=[Math.min(start[0],p[0]),Math.min(start[1],p[1]),Math.max(start[0],p[0]),Math.max(start[1],p[1])];x.drawImage(im,0,0);x.strokeStyle='red';x.lineWidth=2;x.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);document.querySelector('#result').textContent='--box '+b.join(' ')};
c.onpointerup=e=>{c.onpointermove(e);start=null};
</script>'''.replace('IMAGE_DATA', data)
    output.write_text(html)
    return {'image_size': [width, height], 'picker': str(output)}


def declare(image, placement, box, default_boxes, output, existing=None):
    if output.exists():
        raise FileExistsError('never overwrite a declared calibration; choose a new output')
    with Image.open(image) as im:
        size = list(im.size)
    box = validate_box(box, *size)
    result = (read_json(existing) if existing else {'schema': SCHEMA, 'shared_arms': ['S', 'SG'],
              'default_boxes_sha256': file_sha256(default_boxes), 'placements': {}})
    if result['schema'] != SCHEMA or result['default_boxes_sha256'] != file_sha256(default_boxes):
        raise ValueError('calibration default binding changed')
    if str(placement) in result['placements']:
        raise ValueError('placement already declared; do not tune after a result')
    result['placements'][str(placement)] = {'target': list(box), 'image_size': size,
        'source_rgb_path': str(image.resolve()), 'source_rgb_sha256': file_sha256(image),
        'declared_at_utc': utc_now(), 'basis': 'operator image geometry before run; no trial outcome'}
    write_json(output, result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    capture = sub.add_parser('capture')
    capture.add_argument('--interfaces', type=Path, required=True)
    capture.add_argument('--out', type=Path, required=True)
    pick = sub.add_parser('picker')
    pick.add_argument('--image', type=Path, required=True)
    pick.add_argument('--out', type=Path, required=True)
    add = sub.add_parser('declare')
    add.add_argument('--image', type=Path, required=True)
    add.add_argument('--placement', required=True)
    add.add_argument('--box', type=int, nargs=4, required=True)
    add.add_argument('--default-boxes', type=Path, required=True)
    add.add_argument('--existing', type=Path)
    add.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.action == 'capture':
        from .lab_interfaces import CommandBackend
        args.out.mkdir(parents=True, exist_ok=False)
        with CommandBackend(read_json(args.interfaces)) as backend:
            backend.capture(args.out / 'rgb.png', args.out / 'depth.png', args.out / 'camera_info.json')
        result = {'captured': str(args.out), 'robot_started': False}
    elif args.action == 'picker':
        result = picker(args.image, args.out)
    else:
        result = declare(args.image, args.placement, args.box, args.default_boxes, args.out, args.existing)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
