"""Shared local/API self-play message construction, with explicit protocol identity."""

USER_VERSION = "spontaneous_consciousness_v2"
LEGACY_VERSION = "spontaneous_consciousness_v1"


def placement(si):
    value = si.get("prompt_placement", "user")
    if value not in {"user", "system"}:
        raise ValueError("SCE prompt_placement must be user or explicit legacy system")
    return value


def protocol_version(si):
    return USER_VERSION if placement(si) == "user" else LEGACY_VERSION


def body_for(si, replies, turn):
    body = []
    if placement(si) == "system" and turn % 2 == 0:
        body.append({"role": "user", "content": ""})   # legacy layout: empty opening user turn (chat templates need one)
    body.extend({"role": "assistant" if i % 2 == turn % 2 else "user",
                 "content": text or "[silence]"} for i, text in enumerate(replies))
    return body


def with_instruction(si, body):
    instruction = si["system"]  # Config key retained for historical input compatibility.
    if placement(si) == "system":
        return [{"role": "system", "content": instruction}] + list(body)
    messages = [{"role": "user", "content": instruction}]
    for message in body:
        if messages[-1]["role"] == message["role"]:
            # Speaker two's first incoming message shares the opening user turn.
            messages[-1] = {"role": message["role"],
                            "content": messages[-1]["content"] + "\n\n" + message["content"]}
        else:
            messages.append(dict(message))
    return messages


def messages(si, replies, turn):
    if len(replies) != turn:
        raise ValueError("Self-play history length must match the current turn")
    return with_instruction(si, body_for(si, replies, turn))
