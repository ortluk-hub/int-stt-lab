"""Speech-to-text for the Snapdragon 888 HTP.

Two training stages share one vocabulary and one output head:

    pretrain    fp32, Mozilla Common Voice English, general dictation
    fine-tune   QAT from the first epoch, assistant phrases / addresses /
                media control, waveform-level road noise and reverb, with
                pretrain replay mixed in

Only the fine-tuned, QAT-converted graph is exported to QDQ ONNX for the
QAIRT converter.
"""

__all__ = [
    "text",
    "shape",
    "data",
    "preprocess",
    "pcm_cache",
    "augment",
    "model",
    "qat",
    "export",
    "replay",
    "train",
]
