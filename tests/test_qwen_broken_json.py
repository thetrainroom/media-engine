"""Qwen3.5-2B often writes almost-JSON: its descriptions must not be lost.

The responses below are what the model wrote for real clips (from an engine
log, completed where the log cut them off).
"""

from media_engine.extractors.objects_qwen import _parse_batch_response, _parse_objects_and_description

KEY_CLOSED_WITH_APOSTROPHE = """```json
{
  "objects": [
    "road intersection",
    "(multiple) cars",
     "bus",
       "buildings (residential)",
        "fence"
   ],
   "description': "An aerial view of an urban street scene. A yellow bus travels along one road, past the fence."
}
```"""

ITEMS_WITHOUT_OPENING_QUOTE = """```json
{
"objects": [
  "roadway",
 traffic flow",
"white van",
construction site",
sky"]},
"description":"An elevated aerial perspective shows traffic on a multi-lane roadway (with a warehouse labeled 'GUELE') on the left."
}
```"""

ESCAPED_QUOTES_AND_FENCE_INSIDE = """```json
{
  "objects": [
    "roadway",
    "\\"(construction site)\\"",
    \\"buildings\\",
     "sky"
   ],
   "description': "An aerial view of an urban area with trees showing autumn colors under an overcast sky.",
   ```
"""

HTML_KEY_NO_CLOSING_BRACE = """```json
{
    "objects": [
        "curling players",
        \\"MAX WAGNER + CO AG\\"
    ],
    "<span>description">A curling match takes place indoors where players wearing blue jerseys labeled \\"SEMPERLE\\" slide stones (one is sweeping).</span>"
)
```"""


def test_a_key_closed_with_an_apostrophe():
    objects, description = _parse_objects_and_description(KEY_CLOSED_WITH_APOSTROPHE)
    assert description == "An aerial view of an urban street scene. A yellow bus travels along one road, past the fence."
    assert objects == ["road intersection", "(multiple) cars", "bus", "buildings (residential)", "fence"]


def test_list_items_without_their_opening_quote():
    objects, description = _parse_objects_and_description(ITEMS_WITHOUT_OPENING_QUOTE)
    assert objects == ["roadway", "traffic flow", "white van", "construction site", "sky"]
    assert description == "An elevated aerial perspective shows traffic on a multi-lane roadway (with a warehouse labeled 'GUELE') on the left."


def test_escaped_quotes_and_a_fence_inside():
    objects, description = _parse_objects_and_description(ESCAPED_QUOTES_AND_FENCE_INSIDE)
    assert objects == ["roadway", "(construction site)", "buildings", "sky"]
    assert description == "An aerial view of an urban area with trees showing autumn colors under an overcast sky."


def test_a_key_in_html_and_no_closing_brace():
    objects, description = _parse_objects_and_description(HTML_KEY_NO_CLOSING_BRACE)
    assert objects == ["curling players", "MAX WAGNER + CO AG"]
    assert description == 'A curling match takes place indoors where players wearing blue jerseys labeled "SEMPERLE" slide stones (one is sweeping).'


def test_batch_responses_are_read_the_same_way():
    broken = '{\n"action": "The camera pans over a lake",\n"objects": [\n"lake",\n boat"\n],\n"description\': "A boat crosses a calm lake."\n}'
    objects, description = _parse_batch_response(broken)
    assert objects == ["lake", "boat"]
    assert description == "The camera pans over a lake. A boat crosses a calm lake."


def test_good_json_is_unchanged():
    objects, description = _parse_objects_and_description('{"objects": ["bus"], "description": "A yellow bus on a road."}')
    assert objects == ["bus"]
    assert description == "A yellow bus on a road."


def test_an_action_and_a_description_read_as_sentences():
    _, description = _parse_batch_response('{"action": "playing curling", "objects": [], "description": "Players on an ice rink."}')
    assert description == "playing curling. Players on an ice rink."
