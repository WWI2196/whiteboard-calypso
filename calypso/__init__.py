"""Calypso: point any camera at any whiteboard and get a clean, live, person-free copy.

A camera sees the board from the side. The result is flat, evenly lit and live.

    from calypso.settings import load
    from calypso.pipeline import Pipeline
    pipe = Pipeline(load("classroom"))
    result = pipe.process(frame)      # result.board_view is the clean board
"""

__version__ = "0.1.0"
