"""The bodies of the command line's commands (cli.py), one function each.

A command gets the parsed arguments and the way to read the settings, and returns the exit code. What it
needs beyond that it imports inside itself: the healthcheck runs every minute in every container and must
not load pandas, alpaca-py and the research with it.
"""
