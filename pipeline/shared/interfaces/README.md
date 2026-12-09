# Interfaces

[`console.py`](console.py) selects targets, invokes the general pipeline, and prints validation results per TIC. Run `python -m pipeline.console --max-targets 5` to analyze up to five stars, or pass `--target "TIC 261136679"` to select one.

[`telegram_control_bot.py`](telegram_control_bot.py) translates Telegram control commands into scanner requests. [`app/server.py`](../../app/server.py) serves the web dashboard and API.

[Console instructions](../../README.md#run-the-general-pipeline-in-the-console)
