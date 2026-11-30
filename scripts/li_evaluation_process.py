"""Run the unchanged Li evaluator, then close its process-owned vLLM engines."""

from pathlib import Path
import runpy
import sys


def run_evaluation(wrapper, arguments):
    original = sys.argv
    sys.argv = [str(wrapper), *arguments]
    try:
        runpy.run_path(str(wrapper), run_name='__main__')
    finally:
        sys.argv = original
        engines = sys.modules.get('tim.measure.engines')
        shared = getattr(engines, '_SHARED', None)
        for sampler in getattr(shared, 'samplers', {}).values():
            # This API is in the pinned vLLM 0.29.0. Sampling and the JSON write
            # finish before this cleanup; no numerical evaluator code is changed.
            sampler.llm_engine.engine_core.shutdown(timeout=30)
            print('Closed the evaluator-owned vLLM engine.', flush=True)


if __name__ == '__main__':
    run_evaluation(Path(sys.argv[1]), sys.argv[2:])
