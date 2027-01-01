"""Calypso: a clean, live and person-free view of any whiteboard from any camera.

The camera may see the board from the side. The output is flat and evenly lit.

    from calypso.pipeline import Pipeline
    from calypso.settings import load

    pipe = Pipeline(load("classroom"))
    result = pipe.process(frame)  # result.board_view is the clean board
"""

__version__ = "0.1.0"
