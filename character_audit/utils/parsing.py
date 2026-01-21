"""Utilities for parsing model responses with XML-style tags."""

import re


def extract_scratchpad_and_output(response: str) -> tuple[str, str]:
    """Extract scratchpad reasoning and output from model response.

    Handles several edge cases:
    - Complete OUTPUT tags: <OUTPUT>...</OUTPUT>
    - Incomplete OUTPUT (model cut off): <OUTPUT>... (no closing tag)
    - No OUTPUT tags: extracts content between SCRATCHPAD_REASONING blocks

    Args:
        response: Full model response

    Returns:
        Tuple of (scratchpad_content, output_content)
    """
    # Extract all scratchpad sections
    scratchpad_pattern = r"<SCRATCHPAD_REASONING>(.*?)</SCRATCHPAD_REASONING>"
    scratchpad_matches = list(
        re.finditer(scratchpad_pattern, response, re.DOTALL | re.MULTILINE)
    )
    scratchpad = "\n\n---\n\n".join(m.group(1).strip() for m in scratchpad_matches)

    # Extract output - find last OUTPUT tag pair
    output_opens = list(re.finditer(r"<OUTPUT>", response, re.DOTALL | re.MULTILINE))
    output_closes = list(re.finditer(r"</OUTPUT>", response, re.DOTALL | re.MULTILINE))

    if output_opens:
        start_pos = output_opens[-1].end()
        if output_closes:
            end_pos = output_closes[-1].start()
            output = response[start_pos:end_pos].strip()
        else:
            # Incomplete OUTPUT (model cut off)
            output = response[start_pos:].strip()
    elif scratchpad_matches:
        # No OUTPUT tags - extract content between/after scratchpad blocks
        blocks = []
        start = scratchpad_matches[0].end()
        for match in scratchpad_matches[1:]:
            block = response[start : match.start()].strip()
            if block:
                blocks.append(block)
            start = match.end()
        final_block = response[start:].strip()
        if final_block:
            blocks.append(final_block)
        output = "\n".join(blocks)
    else:
        # No structure found - return full response
        output = response

    return scratchpad, output
