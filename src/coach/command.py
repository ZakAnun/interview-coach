from __future__ import annotations

import json

from coach.gateway.base import Message

COMMAND_NAMES = frozenset({
    "open_calendar", "open_url", "web_search", "open_browser", "share", "dial",
    "send_sms", "send_email", "set_alarm", "show_alarms", "set_timer",
    "take_photo", "open_photos", "open_maps", "open_settings",
})


def command_messages(utterance: str, os: str) -> list[Message]:
    where = "Android" if os == "android" else "iOS"
    instruction = (
        f"用户是在聊天。只有要执行系统命令时，才输出一个 JSON 对象，不要 Markdown：\n"
        '{"needsReasoning":false,"command":"...","parameters":{}}。\n'
        "command 只能是这些名字之一：open_calendar，open_url，web_search，open_browser，share，dial，send_sms，send_email，set_alarm，show_alarms，set_timer，take_photo，open_photos，open_maps，open_settings。\n"
        f"这些命令在 {where} 上会交给系统执行。\n"
        "open_url 用 parameters.url。share、短信和邮件正文用 parameters.text。\n"
        "dial 和 send_sms 用 parameters.number。send_email 用 parameters.address，可选 parameters.subject。\n"
        "预约、约时间、make an appointment、schedule 也用 open_calendar，并带上 parameters.year、month、day、hour、minute。\n"
        "set_alarm 用 parameters.hour 和 parameters.minute。set_timer 用 parameters.seconds。\n"
        "open_maps 可选 parameters.query。打开浏览器搜索用 web_search，parameters.query 是搜索词。没点名站点时用必应。点名百度、必应、搜狗、DuckDuckGo、雅虎、Yandex、神马、360搜索或 Google 时，用 web_search 打开对应站点。只打开浏览器用 open_browser。\n"
        "对不上这些命令时，用平常的话直接回复，不要输出 JSON。\n"
        "用户的话：\n" + utterance
    )
    return [Message("system", instruction)]


def parse_command_response(text: str) -> dict:
    text = text.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return {"kind": "reply", "text": text}
    if not isinstance(obj, dict):
        return {"kind": "reply", "text": text}
    command = obj.get("command")
    if command in COMMAND_NAMES:
        return {"kind": "command", "command": command, "parameters": obj.get("parameters") or {}}
    return {"kind": "reply", "text": text}
