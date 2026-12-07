"""Astral Age Sprint entrypoint (standard library only).

Copies the entry's keyframe sheet (keyframes.jpg) to the make.fun
output directory as entry.png and prints that path.
"""
import os
import shutil

out = os.path.join(os.environ.get('MAKEFUN_OUTPUT_DIR', '/output'), 'entry.png')
shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'keyframes.jpg'), out)
print(out)
