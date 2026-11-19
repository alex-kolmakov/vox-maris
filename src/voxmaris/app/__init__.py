"""The Vox Maris app: a local library of hydrophone recordings.

Add a recording (upload a file or give a link) and it is analysed in the background: its sounds
are found and grouped, and a narrated teaser video is made. Open a recording to listen through its
sounds and mark each one. Recordings, their progress and every mark live in the local Postgres
database (`docker compose up -d marks-db`); the browser keeps nothing that matters.

Start it with `python -m voxmaris.app` (or `make app`).
"""
