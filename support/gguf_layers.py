"""Read just a GGUF v2/v3 block count without decoding tokenizer payloads."""
import os
import struct


# GGUF scalar type codes, in order: integers, float, bool, string, array,
# 64-bit integers and double. Strings and arrays are length-prefixed.
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
            6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def get_layer_count(path):
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size

        def take(n):
            data = f.read(n)
            if len(data) != n:
                raise ValueError("Truncated GGUF metadata. Check the model download.")
            return data

        def integer(width):
            return int.from_bytes(take(width), "little")

        def skip(n):
            if n > size - f.tell():
                raise ValueError("Invalid GGUF metadata length. Check the model download.")
            f.seek(n, os.SEEK_CUR)

        def skip_array():
            kind, count = integer(4), integer(8)
            if kind == 8:
                for _ in range(count):
                    skip(integer(8))
            elif kind in _SCALARS:
                skip(count * struct.calcsize("<" + _SCALARS[kind]))
            else:
                raise ValueError(f"Unsupported GGUF array type {kind}.")

        if take(4) != b"GGUF":
            raise ValueError("Expected a GGUF model.")
        version = integer(4)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}.")
        skip(8)  # Tensor count.
        for _ in range(integer(8)):
            length = integer(8)
            if length > 65535:
                raise ValueError("Invalid GGUF key length.")
            key = take(length)
            kind = integer(4)
            if kind == 8:
                skip(integer(8))
            elif kind == 9:
                skip_array()
            elif kind in _SCALARS:
                fmt = "<" + _SCALARS[kind]
                value, = struct.unpack(fmt, take(struct.calcsize(fmt)))
                if key.lower().endswith(b".block_count") and type(value) is int and value > 0:
                    return value
            else:
                raise ValueError(f"Unsupported GGUF metadata type {kind}.")
    return None
