"""Fixed translations for interface labels and for short spoken interjections.

A label like "General" or "Community" has no context, and a translation model
easily picks the wrong sense ("歐盟" for Community). Short exclamations are worse:
given "待って！" or "Wait!" alone, NLLB invents a whole sentence ("現在我們要做些
什麼？"). These common texts are looked up instead.

The whole text must match, apart from case, spacing and the punctuation around
and between the phrases: "ええっ？!!" -> "咦？！！", "あれ、しまった" -> "咦，糟了",
"Fan-tas-tic!" -> "太棒了！". Anything else goes to the model.
Values are Taiwanese usage; Simplified Chinese is derived with OpenCC (tw2sp).
"""
from __future__ import annotations

import re
from typing import Callable, Optional

EN_ZH_TW = {
    # app chrome and menus
    "settings": "設定", "general": "一般", "appearance": "外觀", "about": "關於", "options": "選項",
    "preferences": "偏好設定", "advanced": "進階", "notifications": "通知", "privacy": "隱私權",
    "security": "安全性", "privacy & security": "隱私權與安全性", "privacy and security": "隱私權與安全性",
    "account": "帳戶", "profile": "個人檔案", "language": "語言", "theme": "主題", "display": "顯示",
    "file": "檔案", "edit": "編輯", "view": "檢視", "tools": "工具", "window": "視窗", "help": "說明",
    "keyboard shortcuts": "鍵盤快速鍵", "shortcuts": "快速鍵", "dashboard": "儀表板", "home": "首頁",
    "search": "搜尋", "filter": "篩選", "sort": "排序", "more": "更多", "show more": "顯示更多",
    "show less": "顯示較少", "learn more": "了解更多", "details": "詳細資料", "status": "狀態",
    # actions
    "ok": "確定", "cancel": "取消", "apply": "套用", "save": "儲存", "save as": "另存新檔", "close": "關閉",
    "open": "開啟", "delete": "刪除", "remove": "移除", "add": "新增", "create": "建立", "new": "新增",
    "copy": "複製", "cut": "剪下", "paste": "貼上", "undo": "復原", "redo": "重做", "select all": "全選",
    "rename": "重新命名", "refresh": "重新整理", "reset": "重設", "retry": "重試", "update": "更新",
    "install": "安裝", "uninstall": "解除安裝", "download": "下載", "upload": "上傳", "share": "分享",
    "import": "匯入", "export": "匯出", "print": "列印", "send": "傳送", "submit": "送出", "reply": "回覆",
    "forward": "轉寄", "confirm": "確認", "accept": "接受", "decline": "拒絕", "allow": "允許", "deny": "拒絕",
    "enable": "啟用", "disable": "停用", "on": "開啟", "off": "關閉", "yes": "是", "no": "否",
    "back": "返回", "next": "下一步", "previous": "上一步", "continue": "繼續", "skip": "略過",
    "finish": "完成", "done": "完成", "start": "開始", "stop": "停止", "pause": "暫停", "resume": "繼續",
    "play": "播放", "run": "執行", "go": "前往", "quit": "結束", "exit": "結束", "sign in": "登入", "sign out": "登出", "log in": "登入",
    "log out": "登出", "login": "登入", "logout": "登出", "sign up": "註冊", "register": "註冊",
    "get started": "開始使用", "loading...": "載入中…", "loading": "載入中",
    # web pages
    "blog": "部落格", "product": "產品", "products": "產品", "pricing": "定價", "features": "功能",
    "documentation": "文件", "docs": "文件", "community": "社群", "support": "支援", "contact": "聯絡我們",
    "contact us": "聯絡我們", "about us": "關於我們", "news": "新聞", "careers": "徵才", "faq": "常見問題",
    "terms of service": "服務條款", "privacy policy": "隱私權政策", "on this page": "本頁內容",
    "table of contents": "目錄", "introduction": "簡介", "overview": "概觀", "getting started": "入門",
    "quick start": "快速入門", "next steps": "後續步驟", "reminders": "提醒", "need help?": "需要協助嗎？",
    # games
    "new game": "新遊戲", "load game": "讀取遊戲", "save game": "儲存遊戲", "inventory": "物品欄",
    "items": "道具", "equipment": "裝備", "skills": "技能", "quest": "任務", "quests": "任務", "map": "地圖",
    "level": "等級", "attack": "攻擊", "defense": "防禦", "magic": "魔法", "party": "隊伍",
    "volume": "音量", "sound": "音效", "music": "音樂", "graphics": "畫面", "controls": "操作",
    "resolution": "解析度", "fullscreen": "全螢幕", "subtitles": "字幕", "difficulty": "難度",
}


# Spoken English: dialogue in games and comics. Used when the text is a line of speech
# (ends with ! ? or …), or when it is not a known interface label.
EN_SPOKEN_ZH_TW = {
    "wait": "等等", "hey": "喂", "what": "什麼", "huh": "咦", "eh": "欸", "oh": "喔", "oh no": "糟了",
    "no way": "不會吧", "yes": "是", "yeah": "對啊", "no": "不", "nope": "不要", "ok": "好", "okay": "好",
    "sorry": "對不起", "i'm sorry": "對不起", "thanks": "謝謝", "thank you": "謝謝你", "help": "救命",
    "help me": "救救我", "run": "快跑", "stop": "住手", "look": "你看", "damn": "可惡", "dammit": "可惡",
    "wow": "哇", "whoa": "哇", "hmm": "嗯……", "hm": "嗯", "ugh": "唉", "hi": "嗨", "hello": "你好",
    "bye": "再見", "goodbye": "再見", "really": "真的", "seriously": "真的假的", "great": "太好了",
    "awesome": "太棒了", "fantastic": "太棒了", "amazing": "太厲害了", "who": "誰", "why": "為什麼",
    "where": "在哪裡", "how": "怎麼會", "oops": "哎呀", "ouch": "好痛", "ow": "好痛", "shh": "噓",
    "ha": "哈", "haha": "哈哈", "hahaha": "哈哈哈", "ah": "啊", "aah": "啊啊", "uh": "呃", "um": "呃",
    "uh-oh": "糟了", "what the": "搞什麼", "come on": "拜託", "let's go": "走吧", "go": "上吧",
    "watch out": "小心", "be careful": "小心點", "quiet": "安靜", "shut up": "閉嘴", "me": "我",
    "you": "你", "me too": "我也是", "of course": "當然", "sure": "好啊", "fine": "好吧", "right": "對",
    "good": "很好", "good morning": "早安", "good night": "晚安", "welcome": "歡迎", "welcome back": "歡迎回來",
    "congratulations": "恭喜", "cheers": "乾杯", "hurry": "快點", "hurry up": "快點", "what's wrong": "怎麼了",
    "what happened": "發生什麼事了", "i see": "原來如此", "got it": "知道了", "understood": "了解",
    "no problem": "沒問題", "never mind": "算了", "please": "拜託", "yay": "耶", "hooray": "萬歲",
}

JA_ZH_TW = {
    # interjections and short lines in manga, games and anime
    "え": "咦", "えっ": "咦", "ええっ": "咦咦", "えぇっ": "咦咦", "えー": "欸——", "あれ": "咦", "あれっ": "咦",
    "あ": "啊", "あっ": "啊", "ああ": "啊啊", "あぁ": "啊啊", "わっ": "哇", "わあ": "哇", "うわ": "哇",
    "うわっ": "哇", "うわあ": "哇啊", "きゃっ": "呀", "きゃあ": "呀啊", "ひっ": "噫", "おお": "喔喔",
    "なに": "什麼", "なにっ": "什麼", "何": "什麼", "何っ": "什麼", "なんだと": "你說什麼", "なんで": "為什麼",
    "何で": "為什麼", "どうして": "為什麼", "なんだ": "什麼嘛", "何だ": "什麼嘛",
    "待って": "等等", "まって": "等等", "待て": "站住", "ちょっと": "等一下", "ちょっと待って": "等一下",
    "そうか": "原來如此", "そっか": "這樣啊", "そうなんだ": "原來是這樣", "なるほど": "原來如此",
    "しまった": "糟了", "やばい": "糟糕", "やべ": "糟了", "やべっ": "糟了", "まずい": "不妙",
    "うん": "嗯", "うーん": "嗯……", "ううん": "不是", "はい": "是", "いいえ": "不是", "おい": "喂",
    "ねえ": "欸", "ねぇ": "欸", "ほら": "你看", "よし": "好", "よしっ": "好", "やった": "太好了",
    "すごい": "好厲害", "すごっ": "好厲害", "まさか": "不會吧", "うそ": "騙人的吧", "嘘": "騙人的吧",
    "うそっ": "騙人的吧", "本当": "真的", "ほんと": "真的", "ホント": "真的", "本当に": "真的",
    "ありがとう": "謝謝", "ありがと": "謝啦", "ごめん": "抱歉", "ごめんなさい": "對不起", "すみません": "不好意思",
    "大丈夫": "沒事", "おはよう": "早安", "こんにちは": "你好", "こんばんは": "晚安", "さようなら": "再見",
    "じゃあね": "再見", "またね": "下次見", "おやすみ": "晚安", "行くぞ": "走吧", "行こう": "走吧",
    "助けて": "救命", "危ない": "危險", "痛い": "好痛", "いたっ": "好痛", "痛っ": "好痛", "くそ": "可惡",
    "くそっ": "可惡", "クソ": "可惡", "ちくしょう": "可惡", "畜生": "可惡", "最高": "太棒了",
    "もう最高": "真是太棒了", "かわいい": "好可愛", "だめ": "不行", "ダメ": "不行", "駄目": "不行",
    "わかった": "知道了", "分かった": "知道了", "了解": "了解", "お願い": "拜託", "静かに": "安靜",
    "逃げろ": "快逃", "へえ": "喔", "へぇ": "喔", "ふーん": "哼嗯", "はぁ": "唉", "はあ": "唉", "は": "蛤",
    "いただきます": "我開動了", "ただいま": "我回來了", "おかえり": "歡迎回來", "お疲れ様": "辛苦了",
    "よろしく": "請多指教", "どうした": "怎麼了", "どうしたの": "怎麼了", "誰": "誰", "だれ": "誰",
    "誰だ": "是誰", "どこ": "哪裡", "でも": "可是", "だって": "可是", "もう": "真是的", "あのね": "跟你說喔",
    "えっと": "那個……", "あの": "那個……", "ふふ": "呵呵", "ふふっ": "呵呵", "はは": "哈哈", "あはは": "啊哈哈",
    # interface labels
    "設定": "設定", "キャンセル": "取消", "戻る": "返回", "次へ": "下一步", "決定": "確定", "閉じる": "關閉",
    "保存": "儲存", "削除": "刪除", "編集": "編輯", "検索": "搜尋", "ログイン": "登入", "ログアウト": "登出",
    "ホーム": "首頁", "メニュー": "選單", "オプション": "選項", "ヘルプ": "說明", "スタート": "開始",
    "続ける": "繼續", "つづける": "繼續", "ニューゲーム": "新遊戲", "コンティニュー": "繼續遊戲",
    "はじめから": "從頭開始", "つづきから": "繼續遊戲", "ロード": "讀取", "セーブ": "存檔", "アイテム": "道具",
    "スキル": "技能", "装備": "裝備", "ステータス": "狀態", "クエスト": "任務", "マップ": "地圖", "終了": "結束",
}

_SPOKEN_END = re.compile(r"[!?！？…]|\.\.\.")
# Separators: punctuation (and, in Japanese, spaces) between the phrases of a short line.
_SEP_EN = r"[\s]*[,.!?;:~\u2026\u3001\u3002\uff01\uff1f\uff0c\uff5e\u301c]+[\s]*|^\s+|\s+$"
_SEP_JA = r"[\s,.!?;:~\u2026\u3001\u3002\uff01\uff1f\uff0c\uff5e\u301c\u30fb]+"
_PUNCT = str.maketrans({",": "，", "、": "，", "!": "！", "?": "？", ":": "：", ";": "；", ".": "。",
                        "~": "～", "〜": "～"})


def _key(text: str) -> str:
    return " ".join(text.split()).lower()


def _zh_punct(sep: str) -> str:
    sep = sep.strip().replace("...", "…")
    return sep.translate(_PUNCT).replace("。。。", "…")


def _phrase(core: str, table: dict, latin: bool) -> Optional[str]:
    k = _key(core)
    hit = table.get(k)
    if hit is None and latin and "-" in k:
        # A stammer ("W-wait", "I-I see") or stressed syllables ("Fan-tas-tic").
        k = re.sub(r"\b(\w+)-(?=\1)", "", k)
        hit = table.get(k) or table.get(k.replace("-", ""))
    return hit


def _phrases(text: str, table: dict, latin: bool) -> Optional[str]:
    """Translate a short line made only of known phrases, keeping its punctuation."""
    if len(text) > 40:
        return None
    parts = re.split(f"({_SEP_EN if latin else _SEP_JA})", text)
    out = []
    for i, part in enumerate(parts):
        if i % 2:  # a separator
            out.append(_zh_punct(part))
        elif part.strip():
            hit = _phrase(part, table, latin)
            if hit is None:
                return None
            out.append(hit)
    res = "".join(out).strip()
    return res or None


def lookup(text: str, source: str, target: str, convert: Callable[[str, str], str]) -> Optional[str]:
    """The fixed translation of `text`, or None. `convert(text, opencc_profile)` makes Simplified Chinese."""
    if target not in ("zh-TW", "zh-CN"):
        return None
    hit = None
    if source in ("en", "auto"):
        # A line of speech prefers the spoken sense ("No!" -> "不！"), a label the interface one ("No" -> "否").
        spoken = bool(_SPOKEN_END.search(text))
        exact = EN_ZH_TW.get(_key(text))
        tries = [EN_SPOKEN_ZH_TW, EN_ZH_TW] if spoken else [EN_ZH_TW, EN_SPOKEN_ZH_TW]
        hit = None if spoken else exact
        for table in tries:
            if hit is None:
                hit = _phrases(text, table, latin=True)
        hit = hit or exact
    if hit is None and source in ("ja", "auto"):
        hit = _phrases(text, JA_ZH_TW, latin=False)
    if hit is None:
        return None
    return hit if target == "zh-TW" else convert(hit, "tw2sp")
