# Recording-chain parameters

`philharmonia-banjo-chain.json` is a numerical recording-chain estimate fitted to Philharmonia Orchestra isolated banjo notes.
It contains room/microphone/background/codec model parameters, not a sampled impulse response or audio excerpt.

Source: [Philharmonia sound samples](https://philharmonia.co.uk/resources/sound-samples/), Strings archive.
The source page permits musical use, including commercial works, but restricts making samples available as-is or as a sampler instrument.
That is custom permission, not CC0.
The instrument source assignments and inferred recording chain do not establish the microphone, room or banjo construction as historical facts.

The parameters are MIT-licensed with the rest of the library; the source's terms cover its samples, none of which are included.

`nagra.toml` sets the tape machine, microphones, reverb sends and room parameters; no impulse response or reference waveform is bundled.
The mono presets (`default`, `stage`, `basement`) use physical and design priors checked against recording diagnostics.
The stereo presets (`four-track`, `closet`, `hall`) and `sunlit-targets.toml` are reference-informed settings anchored to whole-record diagnostic proxies (spectrum, stereo width, loudness range, peak crest/kurtosis, quiet-block noise floor and stop-release decay) measured across 26 tracks of *The Velvet Underground & Nico* (1966), *The Velvet Underground* (1969 Closet Mix), *Tigermilk* (1996) and *If You're Feeling Sinister* (1996). Whole-record proxies confound arrangement, mastering and recording chain, so individual mic, tape and room parameters are not independently identified; geometry, crosstalk, spring/plate tank structure and transport parameters are documented priors. No reference audio is included.
