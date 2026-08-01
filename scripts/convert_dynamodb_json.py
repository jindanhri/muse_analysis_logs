"""Convert DynamoDB JSON attribute-value exports to normal JSON.

Usage:
    python3 scripts/convert_dynamodb_json.py INPUT.json OUTPUT.json
    python3 scripts/convert_dynamodb_json.py INPUT.json OUTPUT.json --overwrite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, TextIO

CHUNK_SIZE = 1024 * 1024


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert DynamoDB attribute-value JSON into normal JSON."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to the DynamoDB JSON file to convert.",
    )
    parser.add_argument(
        "output_path",
        type=Path,
        help="Path where the converted normal JSON should be written.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="Number of spaces to use for pretty-printed output. Defaults to 2.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser.parse_args(argv)


def parse_dynamodb_number(value: str) -> int | float:
    """Convert a DynamoDB N string to an int when possible, otherwise a float."""
    if any(character in value for character in ".eE"):
        return float(value)
    return int(value)


def unwrap_dynamodb_value(value: Any) -> Any:
    """Recursively remove DynamoDB attribute-value wrappers from a JSON value."""
    if isinstance(value, list):
        return [unwrap_dynamodb_value(item) for item in value]

    if not isinstance(value, dict):
        return value

    if len(value) == 1:
        type_key, type_value = next(iter(value.items()))
        if type_key == "S":
            return type_value
        if type_key == "N":
            return parse_dynamodb_number(type_value)
        if type_key == "B":
            return type_value
        if type_key == "BOOL":
            if not isinstance(type_value, bool):
                raise ValueError(
                    f"Expected DynamoDB BOOL value to be true or false: {value}"
                )
            return type_value
        if type_key == "NULL":
            return None
        if type_key == "M":
            return {
                map_key: unwrap_dynamodb_value(map_value)
                for map_key, map_value in type_value.items()
            }
        if type_key == "L":
            return [unwrap_dynamodb_value(item) for item in type_value]
        if type_key == "SS":
            return list(type_value)
        if type_key == "NS":
            return [parse_dynamodb_number(item) for item in type_value]
        if type_key == "BS":
            return list(type_value)

    return {
        object_key: unwrap_dynamodb_value(object_value)
        for object_key, object_value in value.items()
    }


def first_non_whitespace_character(input_file: TextIO) -> str:
    while True:
        character = input_file.read(1)
        if character == "":
            raise ValueError("Input JSON file is empty.")
        if not character.isspace():
            return character


def skip_whitespace(buffer: str, position: int) -> int:
    while position < len(buffer) and buffer[position].isspace():
        position += 1
    return position


def read_until_buffer_has_content(
    input_file: TextIO,
    buffer: str,
    position: int,
) -> tuple[str, int, bool]:
    eof = False
    while position >= len(buffer):
        chunk = input_file.read(CHUNK_SIZE)
        if chunk == "":
            eof = True
            break
        buffer = buffer[position:] + chunk
        position = 0
    return buffer, position, eof


def iter_top_level_array_items(input_file: TextIO) -> Any:
    """Yield each item from a top-level JSON array without loading the whole file."""
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0

    buffer, position, eof = read_until_buffer_has_content(input_file, buffer, position)
    if eof:
        raise ValueError("Input JSON file is empty.")

    position = skip_whitespace(buffer, position)
    while position >= len(buffer):
        buffer, position, eof = read_until_buffer_has_content(
            input_file, buffer, position
        )
        if eof:
            raise ValueError("Input JSON file is empty.")
        position = skip_whitespace(buffer, position)

    if buffer[position] != "[":
        raise ValueError("Expected a top-level JSON array.")
    position += 1
    first_item = True

    while True:
        position = skip_whitespace(buffer, position)
        while position >= len(buffer):
            buffer, position, eof = read_until_buffer_has_content(
                input_file, buffer, position
            )
            if eof:
                raise ValueError("Unexpected end of file while reading JSON array.")
            position = skip_whitespace(buffer, position)

        if first_item and buffer[position] == "]":
            ensure_only_trailing_whitespace(input_file, buffer, position + 1)
            return

        if not first_item:
            if buffer[position] == "]":
                ensure_only_trailing_whitespace(input_file, buffer, position + 1)
                return
            if buffer[position] != ",":
                raise ValueError("Expected ',' or ']' after JSON array item.")
            position += 1
            position = skip_whitespace(buffer, position)
            while position >= len(buffer):
                buffer, position, eof = read_until_buffer_has_content(
                    input_file, buffer, position
                )
                if eof:
                    raise ValueError(
                        "Unexpected end of file after JSON array separator."
                    )
                position = skip_whitespace(buffer, position)

        while True:
            try:
                item, end_position = decoder.raw_decode(buffer, position)
                break
            except json.JSONDecodeError as exc:
                chunk = input_file.read(CHUNK_SIZE)
                if chunk == "":
                    raise ValueError(
                        f"Invalid JSON array item near character {position}: {exc}"
                    ) from exc
                buffer += chunk

        yield item
        buffer = buffer[end_position:]
        position = 0
        first_item = False


def ensure_only_trailing_whitespace(
    input_file: TextIO,
    buffer: str,
    position: int,
) -> None:
    while True:
        position = skip_whitespace(buffer, position)
        if position < len(buffer):
            raise ValueError("Unexpected data after top-level JSON array.")

        chunk = input_file.read(CHUNK_SIZE)
        if chunk == "":
            return
        buffer = chunk
        position = 0


def write_streamed_array(
    input_file: TextIO,
    output_file: TextIO,
    indent: int,
) -> int:
    item_count = 0
    item_prefix = " " * indent

    output_file.write("[")
    for item in iter_top_level_array_items(input_file):
        if item_count == 0:
            output_file.write("\n")
        else:
            output_file.write(",\n")

        converted_item = unwrap_dynamodb_value(item)
        item_json = json.dumps(converted_item, indent=indent, ensure_ascii=False)
        output_file.write(
            "\n".join(f"{item_prefix}{line}" for line in item_json.splitlines())
        )
        item_count += 1

    if item_count:
        output_file.write("\n")
    output_file.write("]\n")
    return item_count


def convert_file(
    input_path: Path,
    output_path: Path,
    indent: int = 2,
    overwrite: bool = False,
) -> int | None:
    if indent < 0:
        raise ValueError("--indent must be greater than or equal to 0.")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different.")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Re-run with --overwrite to replace it."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as input_file:
        first_character = first_non_whitespace_character(input_file)
        input_file.seek(0)

        with output_path.open("w", encoding="utf-8") as output_file:
            if first_character == "[":
                return write_streamed_array(input_file, output_file, indent)

            converted_data = unwrap_dynamodb_value(json.load(input_file))
            json.dump(converted_data, output_file, indent=indent, ensure_ascii=False)
            output_file.write("\n")
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    item_count = convert_file(
        input_path=args.input_path,
        output_path=args.output_path,
        indent=args.indent,
        overwrite=args.overwrite,
    )

    if item_count is None:
        print(f"Wrote converted JSON: {args.output_path}")
    else:
        print(f"Wrote {item_count} converted item(s): {args.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
