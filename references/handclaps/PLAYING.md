# Handclaps: playing sheet

```toml
[instruments]
claps = { model = "handclaps", gain_db = 0, pan = 0 }

[handclaps_model]
clappers = 6      # 1–32 people
timing_ms = 12    # 0–50: how far each person sits off the beat
# seed = 7        # picks the group: each person's hands, lean and level
# output_gain = 1 # up to 4
```

Each clap is a short burst of air from the cavity between the palms, sounding that cavity's resonance, plus the slap of skin on skin.
Every clapper has a hand shape of their own (their resonance), a level and a steady lean ahead of or behind the beat; every clap varies around those in shape, time and level, so no two claps are identical.
`clappers` sets the group size and `timing_ms` the spread of the clappers' leans; each clap also scatters by a third of that.
With `clappers = 1` it is one person clapping.
The group is scaled by `1/sqrt(N)`, so more clappers make a wider, thicker clap without multiplying loudness.
`preset`, `seed`, `output_gain`, `clappers` and `timing_ms` are the only `handclaps_model` options; any other key fails.

Use a named pitched MIDI voice (`claps` here), not LilyPond `\drummode` with the GM map (GM key 39 isn't a gesture here).

| MIDI | LilyPond absolute pitch | Gesture | Note length | Useful velocity |
| --- | --- | --- | --- | --- |
| 60 (C4) | `c'` | The whole group claps once | Ignored after the clap | 60–127 |

All other keys fail.
Velocity changes level only, not the hand shape: an accented clap is louder, not sharper.
Every note needs an explicit note-off; an unclosed note fails rendering.
A clap rings its natural tail whatever the note length.

As starting points, not yet listened to: for a gospel or stomp backbeat, write key 60 on beats 2 and 4 with 6–12 clappers and `timing_ms` around 10–20.
A tight, drum-machine-like clap wants a few clappers and a small `timing_ms`; a crowd wants many clappers and a larger spread.

## Balance and limits

Not yet heard by a human; checked only by measurement against recordings.
The stem is mono, with fixed gain and no normalization.
At the default gain the group is much quieter than the other instruments at the same velocity: raise `output_gain` (up to 4) or the track's `gain_db`, and check peaks.
Each person's hand shape is drawn around one fitted resonance; cupped and flat claps are not separate gestures, and there are no finger snaps, thigh slaps or stereo seats in the group.
The resonance is fitted to recordings made in rooms, so some of their rooms may remain in it.
