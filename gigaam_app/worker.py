"""The models behind the window: the Worker owns the Transcriber and runs one job at a time.

The window runs the Worker in a process of its own (WorkerProcess, below). ONNX Runtime holds
Python's interpreter lock for seconds while it opens a GigaAM model, and pywebview runs Python
on every move of the window, so a Worker thread in the window's process froze the window for
about 4 s at each load (measured in session 16). Experiments still use Worker as a thread.

Jobs come in through `jobs`, events go out through the queue given to it:
("loading", model), ("load_failed", model, text), ("loaded", device_label, seconds, model),
("status", text), ("progress", searched, recognised),
("stats", transcript), ("segment", segment), ("finished", transcript or None, written paths),
("download_progress", model, done, total), ("download_done", model, folder or None), ("error", text).

Recognising a selected part again (plan 03, fix.py) sends ("reread_range", request, start, end),
("reread_loading", request, model), ("reread_result", request, model, words or None, error text)
for each model, and ("reread_done", request); when the audio cannot be read,
("reread_failed", request, error text) comes before "reread_done".

Looking for suggested fixes (plan 06) recognises one group of doubtful words the same way:
the job "suggest" sends the same events named suggest_range, suggest_loading, suggest_result
suggest_failed and suggest_done. A "suggest" job may carry more pieces at its end (plan 08
C2, faster-whisper reads them in one batch); each suggest_result then ends with the index of
its piece.

Looking for speakers (plan 07, diarize.py), job ("diarize", request, path, device, threads,
num_speakers, ffmpeg_args), sends ("diarize_loading", request) when the speaker models load,
("diarize_progress", request, done, total), on success ("diarize_found", request, count)
(how many speakers the model found by itself, also when a number was given) and at the end one
("diarize_result", request, turns or None, centroids or None, fragments or None, error text or None):
turns are (start, end, speaker) of the exclusive diarization (one speaker at a time); centroids
are the corresponding 256-dimensional voice embeddings, and fragments hold up to 32 clean-window
embeddings and weights per speaker for reference profile matching. A cancelled job returns no
turns, centroids or fragments and no error text.

Building a reference profile sends ("voice_sample", request, profile_id, path, device, threads,
ffmpeg_args) and returns ("voice_sample_result", request, profile_id, path, embedding or None,
error text or None). The same ONNX speaker model is reused for this and diarization.
"""

import multiprocessing
import os
import queue
import threading
import time

from . import catalog, diarize, download, fix
from .audio import SAMPLE_RATE, decode_audio, decode_range
from .engine import Transcriber
from .outputs import LLM_DOUBT_BELOW, write_outputs
from .paths import restore_child_environment

# Audio decoded around a selection beyond its search windows, so the cut never ends the samples.
REREAD_MARGIN = 0.05
# How often the window's side checks that the model process is still alive, in seconds.
ALIVE_CHECK = 0.5
# Seconds the model process gets to end by itself after its last job, before it is ended.
EXIT_WAIT = 5


class Worker(threading.Thread):
    """Owns the Transcriber. Jobs come in through a queue, events go out through another.

    jobs and cancel may be given (the model process passes its multiprocessing ones);
    by default they are a queue.Queue and a threading.Event."""

    def __init__(self, events, jobs=None, cancel=None):
        super().__init__(daemon=True)
        self.jobs = queue.Queue() if jobs is None else jobs
        self.events = events
        self.cancel = threading.Event() if cancel is None else cancel
        self.engine = None
        self.engine_key = None
        self.spare = {}  # other models loaded to recognise a selected part again: key -> Transcriber
        self.speaker_model = None  # (device, threads, diarize.SpeakerModel), loaded at the first "diarize"

    def run(self):
        while True:
            job = self.jobs.get()
            if job is None:  # stop(): the window has closed
                return
            try:
                if job[0] == "load":
                    self._ensure(job[1])
                elif job[0] == "transcribe":
                    self._transcribe(*job[1:])
                elif job[0] == "download":
                    self._download(job[1])
                elif job[0] == "reread":
                    self._reread(*job[1:])
                elif job[0] == "suggest":
                    self._suggest(*job[1:])
                elif job[0] == "diarize":
                    self._diarize(*job[1:])
                elif job[0] == "voice_sample":
                    self._voice_sample(*job[1:])
                elif job[0] == "whisper_gpu":
                    self._whisper_gpu()
            except Exception as error:  # every failure is shown in the window
                self.events.put(("error", str(error) or type(error).__name__))

    def stop(self, timeout=60):
        """Cancel the running job and wait until it has ended: a cancelled file still
        writes the text found so far. Leaving earlier would also end the process while
        ONNX Runtime threads run, which aborts it on Linux."""
        self.cancel.set()
        while True:  # jobs not started yet are dropped
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
        self.jobs.put(None)
        self.join(timeout)

    def _whisper_gpu(self):
        """Whether whisper.cpp finds a Vulkan video card (the check of gigaam-cli --devices).
        The window asks before Whisper is downloaded: without a card it offers faster-whisper
        instead of whisper.cpp's file (owner 2026-11-29). No library means no card."""
        try:
            from . import whisper_cpp
            found = bool(whisper_cpp.Library.get().gpus())
        except (OSError, RuntimeError):
            found = False
        self.events.put(("whisper_gpu", found))

    def _ensure(self, key):
        if self.engine is not None and self.engine_key == key:
            return self.engine
        model, device, threads = key
        if key in self.spare:  # loaded earlier for a selected part: no second load
            if self.engine is not None:
                self.spare[self.engine_key] = self.engine
            self.engine, self.engine_key = self.spare.pop(key), key
            self.events.put(("loaded", self.engine.device_label, 0.0, model))
            return self.engine
        self._drop_engine()
        self.events.put(("loading", model))
        try:
            engine = Transcriber(model, device=device, cpu_threads=threads or None)
        except Exception as error:
            self.events.put(("load_failed", model, str(error) or type(error).__name__))
            raise
        self.engine, self.engine_key = engine, key
        self.events.put(("loaded", engine.device_label, engine.load_seconds, model))
        return engine

    def _drop_engine(self):
        """Free the main model before another one loads in its place."""
        if self.engine is not None and _uses_directml(self.engine):
            self._free_directml()
        self.engine = None

    def _free_directml(self):
        """Free every loaded model that runs on DirectML: the main one, the spares and the
        speaker models. They load again when they are next needed.

        ONNX Runtime 1.23's DirectML provider: once the newest DirectML session is freed, the
        next run of any other DirectML session crashes the process (access violation in
        Dml::BucketizedBufferAllocator::Alloc), until another DirectML session is opened.
        Freeing an older session is safe. So a model on DirectML is never freed alone while
        others stay (plan 08 C3f: speakers on, model Whisper -> RNNT -> Whisper, the next
        speaker run crashed)."""
        if self.engine is not None and _uses_directml(self.engine):
            self.engine = None  # the next file loads it again (_ensure)
        for key in [key for key, engine in self.spare.items() if _uses_directml(engine)]:
            del self.spare[key]
        if self.speaker_model is not None and _uses_directml(self.speaker_model[2]):
            self.speaker_model = None

    def _download(self, model):
        """model: a catalog key, or its ModelInfo (WorkerProcess sends the ModelInfo, so a
        model registered only in the window's process, like window_check's test model, works)."""
        self.cancel.clear()
        info = model if isinstance(model, catalog.ModelInfo) else catalog.find(model)
        model = info.key
        last = [0.0]

        def progress(done, total):
            now = time.perf_counter()
            if now - last[0] > 0.1 or done == total:
                last[0] = now
                self.events.put(("download_progress", model, done, total))

        try:
            folder = download.install(info, on_progress=progress, should_cancel=self.cancel.is_set)
        except download.DownloadCancelled:
            self.events.put(("download_done", model, None))
            return
        self.events.put(("download_done", model, folder))

    def _transcribe(self, path, key, options, formats, language=None, doubt_below=LLM_DOUBT_BELOW,
                    subtitles_without_punctuation=False, ffmpeg_args=None):
        self.cancel.clear()
        engine = self._ensure(key)
        engine.set_language(language)  # Whisper only; changing it needs no reload
        if self.cancel.is_set():
            self.events.put(("finished", None, []))
            return
        self.events.put(("status", "Поиск речи..."))
        callbacks = {
            "on_progress": lambda stage, fraction: self.events.put(("progress", stage, fraction)),
            "on_segment": lambda segment: self.events.put(("segment", segment)),
            "on_stats": lambda transcript: self.events.put(("stats", transcript)),
            "should_cancel": self.cancel.is_set,
        }
        # Keep older/fake transcribers compatible when no custom filter is configured.
        if ffmpeg_args:
            callbacks["ffmpeg_args"] = ffmpeg_args
        result = engine.transcribe(path, options, **callbacks)
        written = write_outputs(result, formats, doubt_below=doubt_below,
                                subtitles_without_punctuation=subtitles_without_punctuation) if result.segments else []
        self.events.put(("finished", result, written))

    def _engine_for(self, key, on_load=None):
        """A loaded Transcriber for key (model, device, threads): the main one when it
        matches, else a spare one, loaded once and kept. Spares for another device or
        thread count are dropped first, so at most one copy of each model stays loaded."""
        if self.engine is not None and self.engine_key == key:
            return self.engine
        if key not in self.spare:
            stale = [other for other in self.spare if other[1:] != key[1:]]
            if any(_uses_directml(self.spare[other]) for other in stale):
                self._free_directml()
            for other in stale:
                self.spare.pop(other, None)
            if on_load is not None:
                on_load()
            model, device, threads = key
            self.spare[key] = Transcriber(model, device=device, cpu_threads=threads or None)
        return self.spare[key]

    def _reread(self, request, path, windows, models, device, threads, language=None, prompt=None,
                prefix="reread", ffmpeg_args=None):
        """Recognise a selected part again with each model in turn (plan 03 A3).

        windows: ((left_lo, left_hi), (right_lo, right_hi)) from fix.search_windows; the
        cuts go to the quietest point of each. A model that fails reports its error and
        the others still run. prefix names the events: "reread" for a selection,
        "suggest" for a group of doubtful words (plan 06).
        """
        try:
            piece, start = (self._cut(path, windows, ffmpeg_args)
                            if ffmpeg_args else self._cut(path, windows))
        except Exception as error:  # the file is gone or unreadable: no model can run
            self.events.put((prefix + "_failed", request, str(error) or type(error).__name__))
            self.events.put((prefix + "_done", request))
            return
        self.events.put((prefix + "_range", request, start, start + len(piece) / SAMPLE_RATE))
        for model in models:
            try:
                engine = self._engine_for((model, device, threads),
                                          on_load=lambda: self.events.put((prefix + "_loading", request, model)))
                if engine.uses_language:
                    engine.set_language(language)
                words = fix.reread_piece(engine.asr, piece, start, prompt=prompt if engine.uses_language else None)
                self.events.put((prefix + "_result", request, model, words, None))
            except Exception as error:  # one model failing must not hide the others' readings
                self.events.put((prefix + "_result", request, model, None, str(error) or type(error).__name__))
        self.events.put((prefix + "_done", request))

    @staticmethod
    def _cut(path, windows, ffmpeg_args=None):
        """The audio between the quietest points of the two windows of fix.search_windows
        -> (samples, start in seconds)."""
        (left, right) = windows
        offset = max(0.0, left[0] - REREAD_MARGIN)
        duration = right[1] + REREAD_MARGIN - offset
        samples = (decode_range(path, offset, duration, ffmpeg_args=ffmpeg_args)
                   if ffmpeg_args else decode_range(path, offset, duration))
        start = fix.quietest_point(samples, offset, *left)
        end = fix.quietest_point(samples, offset, *right)
        return samples[int(round((start - offset) * SAMPLE_RATE)):int(round((end - offset) * SAMPLE_RATE))], start

    def _suggest(self, request, path, windows, models, device, threads, language=None, prompt=None, more=(),
                 ffmpeg_args=None):
        """Read pieces with doubtful words again for the suggestion search (plan 06).

        The first piece is windows / language; more holds (windows, language) of further
        pieces of a batch (plan 08 C2: faster-whisper reads up to 8 at once, all with one
        language). A model with read_many reads the batch in one call; any other reads the
        pieces one by one. Events: suggest_range and suggest_loading, suggest_result
        (request, model, words or None, error, piece index), suggest_failed when the file
        cannot be read, suggest_done at the end."""
        parts = [(windows, language)] + list(more)
        pieces = []
        try:
            for part_windows, _ in parts:
                pieces.append(self._cut(path, part_windows, ffmpeg_args)
                              if ffmpeg_args else self._cut(path, part_windows))
        except Exception as error:  # the file is gone or unreadable: no model can run
            self.events.put(("suggest_failed", request, str(error) or type(error).__name__))
            self.events.put(("suggest_done", request))
            return
        for samples, start in pieces:
            self.events.put(("suggest_range", request, start, start + len(samples) / SAMPLE_RATE))
        for model in models:
            try:
                engine = self._engine_for((model, device, threads),
                                          on_load=lambda: self.events.put(("suggest_loading", request, model)))
                hint = prompt if engine.uses_language else None
                if len(pieces) > 1 and hasattr(engine.asr, "read_many"):
                    engine.set_language(language)
                    readings = engine.asr.read_many([samples for samples, _ in pieces],
                                                    [start for _, start in pieces], prompt=hint)
                    for index, words in enumerate(readings):
                        self.events.put(("suggest_result", request, model, words, None, index))
                    continue
                for index, ((samples, start), (_, part_language)) in enumerate(zip(pieces, parts)):
                    if engine.uses_language:
                        engine.set_language(part_language)
                    words = fix.reread_piece(engine.asr, samples, start, prompt=hint)
                    self.events.put(("suggest_result", request, model, words, None, index))
            except Exception as error:  # one model failing must not hide the others' readings
                for index in range(len(pieces)):
                    self.events.put(("suggest_result", request, model, None, str(error) or type(error).__name__, index))
        self.events.put(("suggest_done", request))

    def _speaker_model_for(self, device, threads, on_load=None):
        """Load/reuse the ONNX speaker model for diarization and reference samples."""
        folder = catalog.installed_folder(catalog.SPEAKER_MODEL)
        if folder is None:
            raise catalog.ModelNotInstalled(catalog.SPEAKER_MODEL)
        if self.speaker_model is None or self.speaker_model[:2] != (device, threads):
            if on_load is not None:
                on_load()
            if self.speaker_model is not None and _uses_directml(self.speaker_model[2]):
                self._free_directml()
            self.speaker_model = None
            model = diarize.SpeakerModel(folder, device=device, cpu_threads=threads or None)
            self.speaker_model = (device, threads, model)
        return self.speaker_model[2]

    def _diarize(self, request, path, device, threads, num_speakers=None, ffmpeg_args=None):
        """Find who speaks when in a whole file (plan 07)."""
        self.cancel.clear()
        try:
            model = self._speaker_model_for(
                device, threads, on_load=lambda: self.events.put(("diarize_loading", request)))
            audio = decode_audio(path, ffmpeg_args=ffmpeg_args) if ffmpeg_args else decode_audio(path)
            last = [0.0]

            def progress(done, total):
                now = time.perf_counter()
                if now - last[0] > 0.2 or done == total:
                    last[0] = now
                    self.events.put(("diarize_progress", request, done, total))

            result = model.diarize(audio, num_speakers=num_speakers, on_progress=progress,
                                   should_cancel=self.cancel.is_set)
        except Exception as error:
            self.events.put(("diarize_result", request, None, None, str(error) or type(error).__name__))
            return
        if result.cancelled:
            self.events.put(("diarize_result", request, None, None, None))
            return
        turns = [(turn.start, turn.end, turn.speaker) for turn in result.exclusive_turns]
        centroids = result.centroids.tolist() if result.centroids is not None else None
        fragments = None if result.fragments is None else [
            {"embeddings": item["embeddings"].tolist(), "weights": item["weights"].tolist()}
            for item in result.fragments
        ]
        self.events.put(("diarize_found", request, result.found))
        self.events.put(("diarize_result", request, turns, centroids, fragments, None))

    def _voice_sample(self, request, profile_id, path, device, threads, ffmpeg_args=None):
        """Create a reference embedding from one selected local audio file."""
        self.cancel.clear()
        try:
            model = self._speaker_model_for(device, threads)
            samples = decode_audio(path, ffmpeg_args=ffmpeg_args) if ffmpeg_args else decode_audio(path)
            embedding = model.embed_reference(samples)
            self.events.put(("voice_sample_result", request, profile_id, str(path), embedding.tolist(), None))
        except Exception as error:
            self.events.put(("voice_sample_result", request, profile_id, str(path), None,
                             str(error) or type(error).__name__))


def _uses_directml(model):
    """True when a loaded model runs an ONNX Runtime session on DirectML: a Transcriber whose
    GigaAM model is on DirectML (Whisper's engines have no ONNX session of their own; the
    VAD always runs on the CPU), or the speaker models."""
    asr = getattr(model, "asr", None)
    providers = (getattr(asr, "provider", None), getattr(model, "provider", None),
                 getattr(model, "segmentation_provider", None))
    return "DmlExecutionProvider" in providers


# ---------------------------------------------------------------------- the model process

def _job_subject(job):
    """What a job is about, for WorkerProcess when the process ends unexpectedly:
    the model key of a load or a file, the request of a reread or a suggestion search."""
    if job[0] == "load":
        return job[1]
    if job[0] == "transcribe":
        return job[2]
    if job[0] in ("reread", "suggest", "diarize", "voice_sample"):
        return job[1]
    return None


class _ChildJobs:
    """The model process's job queue: tells the window when the last job has ended and
    which job starts, before it runs."""

    def __init__(self, jobs, events):
        self.jobs = jobs
        self.events = events

    def get(self):
        self.events.put(("_job", None, None))  # between jobs
        job = self.jobs.get()
        if job is not None:
            self.events.put(("_job", job[0], _job_subject(job)))
        return job


class _ChildEvents:
    """The model process's event queue: before "loaded" it sends the Worker's engine_key,
    which the controller reads from WorkerProcess.engine_key when "loaded" arrives."""

    def __init__(self, events):
        self.events = events
        self.worker = None

    def put(self, event):
        if event[0] == "loaded":
            self.events.put(("_engine_key", self.worker.engine_key))
        self.events.put(event)


def _end_with_parent(parent):
    """Model process: end at once when the window's process has gone (also when it was
    killed), so no model stays loaded in memory with nobody to use it."""
    parent.join()
    os._exit(0)


def run_model_process(jobs, events, cancel):
    """The model process's main function: a Worker reading jobs until None arrives."""
    restore_child_environment()  # ffmpeg started from here must get the user's libraries (Linux build)
    parent = multiprocessing.parent_process()
    if parent is not None:
        threading.Thread(target=_end_with_parent, args=(parent,), name="gigaam-parent-watch", daemon=True).start()
    outbox = _ChildEvents(events)
    worker = Worker(outbox, jobs=_ChildJobs(jobs, events), cancel=cancel)
    outbox.worker = worker
    worker.run()
    events.put(("_exit",))


class _Jobs:
    """WorkerProcess.jobs: put() sends a job to the model process (a download carries the
    ModelInfo, not only its key); get_nowait() and empty() as on a queue."""

    def __init__(self, owner):
        self.owner = owner

    def put(self, job):
        if job is not None and job[0] == "download" and not isinstance(job[1], catalog.ModelInfo):
            job = ("download", catalog.find(job[1]))
        with self.owner.lock:
            self.owner.inbox.put(job)

    def get_nowait(self):
        return self.owner.inbox.get_nowait()

    def empty(self):
        return self.owner.inbox.empty()


class WorkerProcess:
    """The Worker in a process of its own, used by the window like the Worker thread:
    jobs.put(job), cancel (set / clear / is_set), engine_key, start() and stop().

    A thread here passes the process's events on to the window's events queue. If the
    process ends unexpectedly (a crash in a model library), the window gets an error for
    the job that was running and a new process takes the jobs that were waiting."""

    def __init__(self, events):
        self.events = events
        self.context = multiprocessing.get_context("spawn")  # never fork: the window has threads
        self.cancel = self.context.Event()
        self.engine_key = None
        self.jobs = _Jobs(self)
        self.lock = threading.Lock()   # guards inbox while a new process replaces it
        self.inbox = None              # jobs to the process
        self.process = None
        self.forwarder = None
        self.current = None            # (kind, subject) of the job the process started last
        self.loading = None            # the model the process is opening, between loading and loaded
        self.stopping = False

    def start(self):
        with self.lock:
            self._launch()

    def _launch(self):
        """Start a model process with new queues (called with self.lock held)."""
        self.inbox = self.context.Queue()
        outbox = self.context.Queue()
        self.process = self.context.Process(target=run_model_process, args=(self.inbox, outbox, self.cancel),
                                            name="gigaam-models", daemon=True)
        self.process.start()
        self.forwarder = threading.Thread(target=self._forward, args=(self.process, outbox),
                                          name="gigaam-model-events", daemon=True)
        self.forwarder.start()

    def _forward(self, process, outbox):
        """Pass the process's events on until it says it has ended, or is found gone."""
        while True:
            try:
                event = outbox.get(timeout=ALIVE_CHECK)
            except queue.Empty:
                if process.is_alive():
                    continue
                # Gone: take what it sent just before, then report the job it was on.
                while True:
                    try:
                        event = outbox.get(timeout=0.1)
                    except queue.Empty:
                        break
                    if not self._pass_on(event):
                        return
                self._lost(process)
                return
            if not self._pass_on(event):
                return

    def _pass_on(self, event):
        """Handle one event from the process; False once the process has said it ends."""
        kind = event[0]
        if kind == "_exit":
            return False
        if kind == "_engine_key":
            self.engine_key = event[1]
        elif kind == "_job":
            self.current = event[1:]
        else:
            if kind == "loading":
                self.loading = event[1]
            elif kind in ("loaded", "load_failed"):
                self.loading = None
            self.events.put(event)
        return True

    def _lost(self, process):
        """The process ended without being asked: tell the window, start a new one."""
        if self.stopping:
            return
        text = (f"Процесс распознавания неожиданно завершился (код {process.exitcode}). "
                "Модель загрузится заново при следующем запуске.")
        with self.lock:
            waiting = []
            while True:  # jobs the old process had not started yet go to the new one
                try:
                    waiting.append(self.inbox.get(timeout=0.1))
                except (queue.Empty, OSError, EOFError):
                    break
            self.engine_key = None
            current, self.current = self.current, None
            loading, self.loading = self.loading, None
            self._launch()
            for job in waiting:
                self.inbox.put(job)
        kind, subject = current if current else (None, None)
        if kind in ("reread", "suggest"):
            self.events.put((kind + "_failed", subject, text))
            self.events.put((kind + "_done", subject))
            return
        if kind == "diarize":
            self.events.put(("diarize_result", subject, None, None, text))
            return
        if kind == "voice_sample":
            self.events.put(("voice_sample_result", subject, None, "", None, text))
            return
        if loading is not None:
            self.events.put(("load_failed", loading, text))
        self.events.put(("error", text))

    def stop(self, timeout=60):
        """Cancel the running job and wait until the process has ended: a cancelled file
        still writes the text found so far, and its last events reach the window."""
        self.stopping = True
        self.cancel.set()
        with self.lock:
            while True:  # jobs not started yet are dropped
                try:
                    self.inbox.get_nowait()
                except (queue.Empty, OSError, EOFError):
                    break
            self.inbox.put(None)
        self.forwarder.join(timeout)
        self.process.join(EXIT_WAIT)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(EXIT_WAIT)
