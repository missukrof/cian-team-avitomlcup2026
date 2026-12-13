"""Stages from raw data to a submission file, run with the original commands.

A working folder gets a copy of the frozen sources with its own paths substituted. Every stage
is one original script with the arguments it was run with; the stage table for a mix is built
from the mix manifest and the line passports. Model weights are produced inside the working
folder only; nothing is taken from an earlier working copy.
"""
