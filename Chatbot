"""A chatbot built from scratch: no API key, no model, no ML libraries.

How it works:
  1. Each "intent" has example phrases. We turn them into TF-IDF vectors
     (a classic way to score how much a sentence matches a document).
  2. Your message is vectorised the same way and compared with every example
     using cosine similarity. The best match above a threshold wins.
  3. A few special skills run before matching: calculator, name memory,
     and "teach:" so the bot can learn new answers while you chat.
"""

import ast
import math
import operator
import random
import re
from collections import Counter
from datetime import datetime

# --------------------------------------------------------------------------
# Text processing
# --------------------------------------------------------------------------

STOPWORDS = {"a", "an", "the", "is", "am", "are", "of", "to", "and", "it",
             "in", "on", "at", "for", "please", "do", "does"}


def stem(word):
    """Very small stemmer so 'jokes' matches 'joke', 'helping' matches 'help'."""
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text):
    words = re.findall(r"[a-z0-9']+", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


class TfidfIndex:
    """Tiny TF-IDF search index over a list of example phrases."""

    def __init__(self, phrases):
        self.docs = [tokenize(p) for p in phrases]
        n = len(self.docs)
        df = Counter()
        for doc in self.docs:
            df.update(set(doc))
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self.vectors = [self._vectorise(d) for d in self.docs]

    def _vectorise(self, tokens):
        counts = Counter(tokens)
        vec = {t: c * self.idf[t] for t, c in counts.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def best_match(self, text):
        """Return (index_of_best_phrase, cosine_score)."""
        q = self._vectorise(tokenize(text))
        if not q:
            return -1, 0.0
        scores = [sum(w * v.get(t, 0.0) for t, w in q.items())
                  for v in self.vectors]
        best = max(range(len(scores)), key=scores.__getitem__)
        return best, scores[best]


# --------------------------------------------------------------------------
# Knowledge: intents (edit these to change what the bot knows)
# --------------------------------------------------------------------------

INTENTS = [
    {"tag": "greeting",
     "patterns": ["hello", "hi", "hey", "good morning", "good evening",
                  "hi there", "howdy", "what's up", "yo"],
     "responses": ["Hello! How can I help?", "Hey there! What's on your mind?",
                   "Hi! Ask me anything, or say 'help' to see what I can do."]},
    {"tag": "how_are_you",
     "patterns": ["how are you", "how are you doing", "how's it going",
                  "how do you feel"],
     "responses": ["I'm running smoothly, thanks for asking! How about you?",
                   "Doing great for a pile of Python. You?"]},
    {"tag": "name",
     "patterns": ["what is your name", "who are you", "what are you called",
                  "tell me about yourself", "introduce yourself"],
     "responses": ["I'm a chatbot written from scratch in Python. No API key, "
                   "no cloud model, just TF-IDF and some rules."]},
    {"tag": "how_built",
     "patterns": ["how do you work", "how were you built", "are you ai",
                  "are you a real ai", "what technology do you use",
                  "do you use gpt", "are you chatgpt"],
     "responses": ["I match your message against example phrases using TF-IDF "
                   "and cosine similarity, then pick a reply. It's much simpler "
                   "than a large language model, but it's fully yours to read "
                   "and change."]},
    {"tag": "help",
     "patterns": ["help", "what can you do", "commands", "how do i use you",
                  "what can i ask"],
     "responses": ["I can chat, tell jokes, give the time and date, do math "
                   "(try '12 * (3 + 4)'), remember your name ('my name is "
                   "Sam'), and learn: type 'teach: question => answer'."]},
    {"tag": "joke",
     "patterns": ["tell me a joke", "joke", "make me laugh", "say something funny",
                  "got any jokes"],
     "responses": ["Why do programmers prefer dark mode? Because light attracts bugs.",
                   "There are 10 kinds of people: those who understand binary and those who don't.",
                   "A SQL query walks into a bar, sees two tables and asks: 'Can I join you?'"]},
    {"tag": "time",
     "patterns": ["what time is it", "current time", "tell me the time",
                  "what's the time"],
     "responses": ["__TIME__"]},
    {"tag": "date",
     "patterns": ["what is the date", "what day is it", "today's date",
                  "what's today", "what is today"],
     "responses": ["__DATE__"]},
    {"tag": "thanks",
     "patterns": ["thanks", "thank you", "thanks a lot", "much appreciated",
                  "cheers"],
     "responses": ["You're welcome!", "Anytime!", "Happy to help."]},
    {"tag": "goodbye",
     "patterns": ["bye", "goodbye", "see you later", "see you", "talk later",
                  "i have to go"],
     "responses": ["Goodbye! Come back anytime.", "See you later!"]},
    {"tag": "weather",
     "patterns": ["what's the weather", "is it raining", "weather forecast",
                  "how hot is it outside"],
     "responses": ["I can't look outside or check live data, since I have no "
                   "internet access by design. A weather app will do better."]},
    {"tag": "python",
     "patterns": ["what is python", "tell me about python", "why use python",
                  "should i learn python"],
     "responses": ["Python is a readable, general-purpose programming language "
                   "popular for web apps, data science, automation and AI."]},
    {"tag": "streamlit",
     "patterns": ["what is streamlit", "tell me about streamlit",
                  "how do i deploy streamlit", "deploy this app"],
     "responses": ["Streamlit turns Python scripts into web apps. To deploy "
                   "this one: push the repo to GitHub, then create an app at "
                   "share.streamlit.io pointing at app.py."]},
]

FALLBACKS = [
    "I'm not sure I understand. Could you rephrase that?",
    "Hmm, I don't know that one yet. You can teach me with "
    "'teach: your question => my answer'.",
    "I didn't catch that. Try 'help' to see what I can do.",
]

# --------------------------------------------------------------------------
# Safe calculator (never uses eval on raw text)
# --------------------------------------------------------------------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _calc(node):
    if isinstance(node, ast.Expression):
        return _calc(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _calc(node.left), _calc(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_calc(node.operand))
    raise ValueError("unsupported expression")


def try_math(text):
    cleaned = re.sub(r"^(what is|what's|calculate|compute|solve)\s+", "",
                     text.lower().strip().rstrip("?=! ."))
    if not re.fullmatch(r"[\d\s+\-*/().%^]+", cleaned):
        return None
    if not re.search(r"\d", cleaned) or not re.search(r"[+\-*/%^]", cleaned):
        return None
    try:
        result = _calc(ast.parse(cleaned.replace("^", "**"), mode="eval"))
    except ZeroDivisionError:
        return "Division by zero is undefined."
    except (ValueError, SyntaxError, OverflowError):
        return None
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    elif isinstance(result, float):
        result = round(result, 6)
    return f"{result}"


# --------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------

class ChatBot:
    THRESHOLD = 0.35  # minimum cosine similarity to accept a match

    def __init__(self):
        self.user_name = None
        self.last_was_fallback = False
        self.taught = []  # (question, answer) pairs learned this session
        self._rebuild()

    def _rebuild(self):
        self.phrases, self.responses = [], []
        for intent in INTENTS:
            for p in intent["patterns"]:
                self.phrases.append(p)
                self.responses.append(intent["responses"])
        for q, a in self.taught:
            self.phrases.append(q)
            self.responses.append([a])
        self.index = TfidfIndex(self.phrases)

    # -- skills ------------------------------------------------------------

    def _teach(self, text):
        m = re.match(r"\s*teach\s*:\s*(.+?)\s*=>\s*(.+)", text, re.I | re.S)
        if not m:
            return None
        question, answer = m.group(1).strip(), m.group(2).strip()
        self.taught.append((question, answer))
        self._rebuild()
        return f"Got it! Now if you ask something like \"{question}\", I'll answer that."

    def _remember_name(self, text):
        m = re.search(r"\b(?:my name is|call me|i am called|i'm called)\s+([A-Za-z][\w'-]*)",
                      text, re.I)
        if m:
            self.user_name = m.group(1).capitalize()
            return f"Nice to meet you, {self.user_name}!"
        return None

    def _ask_name(self, text):
        if re.search(r"\b(what'?s|what is|do you know) my name\b", text, re.I):
            if self.user_name:
                return f"Your name is {self.user_name}."
            return "I don't know yet. Tell me with 'my name is ...'."
        return None

    # -- main entry point --------------------------------------------------

    def reply(self, text):
        text = text.strip()
        if not text:
            return "Say something and I'll respond!"

        for skill in (self._teach, self._remember_name, self._ask_name, try_math):
            result = skill(text)
            if result is not None:
                self.last_was_fallback = False
                return result

        idx, score = self.index.best_match(text)
        if idx == -1 or score < self.THRESHOLD:
            self.last_was_fallback = True
            return random.choice(FALLBACKS)

        self.last_was_fallback = False
        answer = random.choice(self.responses[idx])
        if answer == "__TIME__":
            return "It's " + datetime.now().strftime("%I:%M %p").lstrip("0") + " (server time)."
        if answer == "__DATE__":
            return "Today is " + datetime.now().strftime("%A, %B %d, %Y") + "."
        if self.user_name and answer.startswith(("Hello", "Hey", "Hi")):
            answer = answer.replace("!", f", {self.user_name}!", 1)
        return answer


if __name__ == "__main__":
    bot = ChatBot()
    print("Bot ready. Type 'quit' to exit.")
    while True:
        msg = input("you > ")
        if msg.lower() in {"quit", "exit"}:
            break
        print("bot >", bot.reply(msg))
