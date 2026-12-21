"""Fixed translations for common one-word or two-word interface labels.

A label like "General" or "Community" has no context, and a translation model
easily picks the wrong sense ("歐盟" for Community). These standard labels are
looked up instead. Only an exact match of the whole text counts (case and
surrounding spaces ignored); anything longer goes to the model.
Values are Taiwanese usage; Simplified Chinese is derived with OpenCC (tw2sp).
"""
from __future__ import annotations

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
    "play": "播放", "quit": "結束", "exit": "結束", "sign in": "登入", "sign out": "登出", "log in": "登入",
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


def _key(text: str) -> str:
    return " ".join(text.split()).lower()


def lookup(text: str, source: str, target: str, convert: Callable[[str, str], str]) -> Optional[str]:
    """The fixed translation of `text`, or None. `convert(text, opencc_profile)` makes Simplified Chinese."""
    if source not in ("en", "auto") or target not in ("zh-TW", "zh-CN"):
        return None
    hit = EN_ZH_TW.get(_key(text))
    if hit is None:
        return None
    return hit if target == "zh-TW" else convert(hit, "tw2sp")
