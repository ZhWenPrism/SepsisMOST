"""Structural checks shared by NumPy archive readers."""

def require_unique_arrays(archive):
    names=archive.files
    if len(names) != len(set(names)):
        raise ValueError("duplicate array names in NumPy archive")
