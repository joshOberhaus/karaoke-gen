"""Local Whisper transcription using the whisper Python library."""
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union
from pathlib import Path
import logging

from lyrics_transcriber.types import TranscriptionData, LyricsSegment, Word
from lyrics_transcriber.transcribers.base_transcriber import BaseTranscriber, TranscriptionError
from lyrics_transcriber.utils.word_utils import WordUtils


@dataclass
class LocalWhisperConfig:
    """Configuration for local Whisper transcription."""

    model: str = "medium"  # tiny, base, small, medium, large
    device: Optional[str] = None  # None for auto-detection, or "cuda" / "cpu"
    language: Optional[str] = None  # Force language, or None for auto-detection
    temperature: float = 0.2
    best_of: int = 5
    beam_size: int = 5
    word_timestamps: bool = True


class LocalWhisperTranscriber(BaseTranscriber):
    """Transcription service using local Whisper installation."""

    def __init__(
        self,
        cache_dir: Union[str, Path],
        config: Optional[LocalWhisperConfig] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """Initialize local Whisper transcriber."""
        super().__init__(cache_dir=cache_dir, logger=logger)

        self.config = config or LocalWhisperConfig()

        # Import whisper lazily to avoid import errors if not installed
        try:
            import whisper
            self.whisper = whisper
        except ImportError:
            raise TranscriptionError(
                "Whisper module not installed. Install with: pip install openai-whisper"
            )

        # Load model
        self.logger.info(f"Loading Whisper {self.config.model} model...")
        try:
            self.model = self.whisper.load_model(
                self.config.model, device=self.config.device
            )
            self.logger.info(f"Whisper model loaded successfully on {self.model.device}")
        except Exception as e:
            raise TranscriptionError(f"Failed to load Whisper model: {str(e)}")

    def get_name(self) -> str:
        return "LocalWhisper"

    def _perform_transcription(self, audio_filepath: str) -> Dict[str, Any]:
        """Perform transcription using local Whisper.
        
        Returns raw dictionary data that will be cached, then converted to TranscriptionData.
        """
        self.logger.info(f"Starting local Whisper transcription for {audio_filepath}")

        try:
            # Run transcription - this returns a dict with 'segments', 'text', 'language', etc.
            result = self.model.transcribe(
                audio_filepath,
                language=self.config.language,
                temperature=self.config.temperature,
                best_of=self.config.best_of,
                beam_size=self.config.beam_size,
                word_timestamps=self.config.word_timestamps,
            )

            # Return raw dict for caching - conversion happens in _convert_result_format
            return result

        except Exception as e:
            raise TranscriptionError(f"Local Whisper transcription failed: {str(e)}")

    def _convert_result_format(self, raw_data: Dict[str, Any]) -> TranscriptionData:
        """Convert Whisper output to standard format."""
        self._validate_response(raw_data)

        all_words = []
        segments = []

        # Process each segment
        for seg in raw_data.get("segments", []):
            # Extract words from this segment
            segment_words = []
            if "words" in seg and seg["words"]:
                for word_data in seg["words"]:
                    word = Word(
                        id=WordUtils.generate_id(),
                        text=word_data.get("word", "").strip(),
                        start_time=word_data.get("start", 0.0),
                        end_time=word_data.get("end", 0.0),
                        confidence=word_data.get("probability"),
                    )
                    segment_words.append(word)
                    all_words.append(word)

            # Create segment
            segment = LyricsSegment(
                id=WordUtils.generate_id(),
                text=seg.get("text", "").strip(),
                words=segment_words,
                start_time=seg.get("start", 0.0),
                end_time=seg.get("end", 0.0),
            )
            segments.append(segment)

        return TranscriptionData(
            segments=segments,
            words=all_words,
            text=raw_data.get("text", ""),
            source=self.get_name(),
            metadata={
                "language": raw_data.get("language", "en"),
                "model": self.config.model,
            },
        )

    def _validate_response(self, raw_data: Dict[str, Any]) -> None:
        """Validate the response contains required fields."""
        if "segments" not in raw_data:
            raise TranscriptionError("Response missing required 'segments' field")
        if "text" not in raw_data:
            raise TranscriptionError("Response missing required 'text' field")
