# Research ethics, data and attribution
[한국어](policy.ko.md) · [Index](../README.md)

## Knowledge sharing without voice assets
This lab shares technical knowledge without distributing identifiable human or character voices. Original and synthesized audio, style tensors, embeddings, trained weights, intermediate states, individual profiles, game audio and dialogue are excluded. Measurements with unresolved rights and potentially re-identifiable results are withheld.

Research involving real voices requires appropriate consent and data permissions. Do not impersonate people, circumvent authentication or distribute deceptive synthetic speech.

## Attribution and copyright
- [Supertonic 3 model card](https://huggingface.co/Supertone/supertonic-3): Supertone; consult its model card and license for the weight terms.
- [Official Supertonic code archive](https://github.com/supertone-oss-archive/supertonic): official example source under MIT, distinct from the model license.
- [supertonic.embed](https://github.com/kdrkdrkdr/supertonic.embed): external implementation referenced for context on local modifications.
- [supertonic-pytorch](https://github.com/chantysothy/supertonic-pytorch): reference to an external PyTorch implementation.

No third-party voice data or model weights are bundled. The V71 converter adaptation and V4-C prosody utilities include attributed MIT-derived portions; see [V71 notices](../v71-training/THIRD_PARTY_NOTICES.md) and [V4-C notices](../v4c-voice-builder/THIRD_PARTY_NOTICES.md). External research is not claimed as our own. No additional reuse license for original documentation is granted until the owner selects one.

## Corrections
Factual and attribution errors can be corrected. Uncertain findings are distinguished from established facts. Excluding voice assets does not guarantee that every copyright or other rights issue has been resolved.

## ST100 research-prompt exception
As authorized on 2026-12-11, the [ST100-KO](../st100-ko/README.md) release contains only the 100 generic research prompts. Game dialogue, speaker-specific assets, recordings, generated audio, embeddings and collection metadata remain excluded. No separate reuse license is granted.
