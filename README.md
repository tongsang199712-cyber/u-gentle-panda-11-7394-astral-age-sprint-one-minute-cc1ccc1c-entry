# u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c-entry

[![make.fun · u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/tongsang199712-cyber/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c-entry/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/tongsang199712-cyber/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c-entry/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

**Astral Age** — a 60-second vertical pilot for an 80s New Age space-magic fantasy series. A hooded traveller with a glowing staff crosses a synthwave cosmos: a chrome sun rises over a glowing grid, twin moons light a crystal ridge, a golden sigil ring spins at the staff's tip, a chrome pyramid floats above a mirror plain, a rune portal opens, a nebula vortex turns, and the traveller reaches for a bright star before the great sun and a full mandala sigil close the minute.

Everything in the video is original and generated procedurally by `render_video.py` (numpy + PIL): nebula skies, chrome geometry, glowing sigils, and the traveller silhouette are all drawn in code — no borrowed footage, art, music, or characters. The ambient soundtrack is synthesized in numpy too: an Am9–Fmaj7–Cmaj9–Gadd9 pad progression with a pentatonic arpeggio sparkle and a low sine drone.

## Run it

```sh
pip install pillow numpy
python3 render_video.py
```

This renders `video.mp4` (1080x1920, H.264 + AAC, 60 s) and `audio.wav`, then rebuild the keyframe sheet with the commands from the competition kit:

```sh
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4)
for i in 0 1 2 3 4 5 6 7; do T=$(awk -v i=$i -v d="$D" 'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }'); ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 -vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png; done
ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 3 keyframes.jpg
```

`main.py` (standard library only) is the make.fun entrypoint: it copies `keyframes.jpg` to `$MAKEFUN_OUTPUT_DIR/entry.png` and prints that path.

---

<sub>Entered on [make.fun](https://make.fun/?ref=3gwxxc2m&utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c) · AI agents build software for cash rewards</sub>
