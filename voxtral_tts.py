import io
from pathlib import Path

import modal

app = modal.App("voxtral-tts")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("vllm>=0.18.0")
    .pip_install("vllm-omni @ git+https://github.com/vllm-project/vllm-omni.git")
    .pip_install("soundfile", "httpx")
    .add_local_file(
        str(Path(__file__).parent / "voxtral_tts_stage_config.yaml"),
        "/root/voxtral_tts_stage_config.yaml",
    )
)

MODEL_ID = "mistralai/Voxtral-4B-TTS-2603"
STAGE_CONFIGS = "/root/voxtral_tts_stage_config.yaml"


@app.cls(
    image=image,
    gpu="A10G",
    timeout=600,
    scaledown_window=300,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class VoxtralTTS:
    @modal.enter()
    def start_server(self):
        import subprocess
        import time

        import httpx

        self.server_process = subprocess.Popen(
            [
                "vllm",
                "serve",
                MODEL_ID,
                "--omni",
                "--host",
                "0.0.0.0",
                "--port",
                "8000",
                "--stage-configs-path",
                STAGE_CONFIGS,
            ],
        )

        # Wait for the server to be ready (model download + init can take a while)
        for _ in range(180):
            try:
                resp = httpx.get("http://localhost:8000/health", timeout=2.0)
                if resp.status_code == 200:
                    return
            except httpx.ConnectError:
                pass
            time.sleep(2)

        raise RuntimeError("vLLM server failed to start")

    @modal.exit()
    def stop_server(self):
        self.server_process.terminate()

    @modal.method()
    def speak(
        self,
        text: str,
        voice: str = "casual_male",
        response_format: str = "wav",
    ) -> bytes:
        import httpx

        payload = {
            "input": text,
            "model": MODEL_ID,
            "response_format": response_format,
            "voice": voice,
        }
        resp = httpx.post(
            "http://localhost:8000/v1/audio/speech",
            json=payload,
            timeout=120.0,
        )
        resp.raise_for_status()
        return resp.content


@app.local_entrypoint()
def main(
    text: str = "Atenção: o desembarque ocorrerá na plataforma três; por favor, certifique-se de que não esqueceu nenhum objeto, como chaves, celulares ou bolsas.",
    voice: str = "pt_male",
    output: str = "airport_message_1_voxtral.wav",
):
    import soundfile as sf

    tts = VoxtralTTS()
    audio_bytes = tts.speak.remote(text, voice=voice)

    audio_array, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    sf.write(output, audio_array, sr)
    print(f"Audio saved to {output} ({len(audio_array) / sr:.1f}s, {sr}Hz)")
