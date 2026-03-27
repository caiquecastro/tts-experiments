from pathlib import Path

import sounddevice as sd
from pocket_tts import TTSModel

DEFAULT_TEXT = "Suellen, me traz um pouco de água, por favor!"
DEFAULT_VOICE_FILE = Path(__file__).with_name("caique-recording.mp3")


def main() -> None:
    tts = TTSModel.load_model()

    try:
        voice_state = tts.get_state_for_audio_prompt(DEFAULT_VOICE_FILE)
    except ValueError as err:
        # pocket-tts raises this when gated voice-cloning weights are unavailable.
        if "voice cloning" in str(err).lower():
            raise SystemExit(
                "Voice cloning model is unavailable.\n"
                "1) Accept terms at https://huggingface.co/kyutai/pocket-tts\n"
                "2) Run: uvx hf auth login\n"
                "3) Run this script again."
            ) from err
        raise

    audio = tts.generate_audio(voice_state, DEFAULT_TEXT)
    sd.play(audio.numpy(), samplerate=tts.sample_rate)
    sd.wait()


if __name__ == "__main__":
    main()
