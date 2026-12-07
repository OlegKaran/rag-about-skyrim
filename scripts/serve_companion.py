"""Time-bounded Skyrim-only endpoint for desktop integration checks on Kaggle."""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tes_rag.config import load_settings
from tes_rag.pipeline import RAGPipeline
from tes_rag.ui import build_app, gradio_auth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default=None)
    parser.add_argument('--minutes', type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.minutes <= 120:
        parser.error('--minutes must be between 1 and 120')
    settings = load_settings(game='Skyrim')
    auth = gradio_auth([settings])
    pipeline = RAGPipeline(settings, device=args.device)
    pipeline.warm_live_search()
    app = build_app(pipeline, 'Skyrim', personal_api=True)
    try:
        app.queue(max_size=8).launch(server_name='0.0.0.0', share=True,
            auth=auth,
            prevent_thread_lock=True, show_api=False)
        if not app.share_url:
            raise RuntimeError('Could not create the public Gradio link')
        expires = datetime.now(UTC) + timedelta(minutes=args.minutes)
        report = {'url': app.share_url, 'game': 'Skyrim', 'expires_at': expires.isoformat(),
                  'duration_minutes': args.minutes, 'auth': bool(auth)}
        output = Path('/kaggle/working/companion')
        output.mkdir(parents=True, exist_ok=True)
        (output / 'server-report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('COMPANION_READY ' + json.dumps(report), flush=True)
        # End this GPU job even when the desktop user disconnects or forgets it.
        deadline = time.monotonic() + args.minutes * 60
        while time.monotonic() < deadline:
            time.sleep(min(5, max(0, deadline - time.monotonic())))
    finally:
        app.close()
        pipeline.close()
        print('COMPANION_STOPPED', flush=True)


if __name__ == '__main__':
    main()
