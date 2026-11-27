"""Close the loop: the trained model as a tool an agent can call.

    python train.py          # writes params.pkl
    python router_tool.py
"""
import pickle

import jax

from featurize import featurize
from train import apply

# What you'd register with the agent: a name, a description, an input schema.
TOOL_SPEC = {
    "name": "route_request",
    "description": "Pick which device tool handles a user request, "
                   "or return null if none fits.",
    "input_schema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
}


@jax.jit
def predict_proba(params, x):
    return jax.nn.softmax(apply(params, x), axis=-1)   # eval mode: no key


def route_request(text, params, labels, threshold=0.5):
    """Text in, tool name out. Low confidence or out-of-scope -> None."""
    p = predict_proba(params, featurize([text]))[0]
    i = int(p.argmax())
    conf = float(p[i])
    if labels[i] == "oos" or conf < threshold:
        return {"tool": None, "confidence": round(conf, 3),
                "note": "no tool fits, hand back to the LLM"}
    return {"tool": labels[i], "confidence": round(conf, 3)}


if __name__ == "__main__":
    with open("params.pkl", "rb") as f:
        saved = pickle.load(f)

    for text in [
        "wake me up at 6:30 tomorrow",
        "how many ounces are in a liter",
        "write me a poem about the sea",        # out of scope
    ]:
        print(f"{text!r:40} -> {route_request(text, saved['params'], saved['labels'])}")
