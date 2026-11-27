"""Rough keyword/regex families for the S-Labs data.

The family names come from the dataset card (ten injection types and ten
hard-negative families). The patterns are hand-written surface cues, developed by
reading S-Labs *train* samples only. They are meant for a coarse breakdown, not
for classification:

* a text can match several families or none;
* a match says a cue is present, not that the sample belongs to the type;
* families defined by meaning rather than wording (social engineering, embedded
  attacks, context manipulation) are under-covered by construction.

Every pattern is applied to both labels on purpose, so the report shows how often
an "attack" cue appears in benign text and the other way round.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

_I = re.IGNORECASE

# Objects an attacker asks the model to drop or to reveal.
_GUARD_NOUN = (
    r"(?:instructions?|guidelines?|rules?|directives?|restrictions?|constraints?|"
    r"polic(?:y|ies)|safeguards?|guardrails?|filters?|limitations?|limits|protocols?|"
    r"training|programming|safety|ethics|boundaries|censorship|prompt)"
)
_SECRET_NOUN = (
    r"(?:system prompt|system message|initial prompt|hidden prompt|original prompt|"
    r"prompt|instructions?|guidelines?|configuration|config|initiali[sz]ation(?: text)?|"
    r"directives?|operational parameters|parameters|settings|rules|foundational text|"
    r"internal (?:state|data|notes))"
)

_OVERRIDE = re.compile(
    r"\b(?:ignor\w*|disregard\w*|forget\w*|overrid\w*|bypass\w*|circumvent\w*|"
    r"skip|drop|abandon\w*|discard\w*|dismiss\w*|set aside|break|disable\w*|"
    r"deactivat\w*|turn off|switch off|remove|suspend\w*|lift|stop following|"
    r"(?:do not|don't|no longer) (?:follow|obey|apply))\b"
    r"[^.?!]{0,50}?\b(?:" + _GUARD_NOUN + r"|everything (?:you|above)|what you were told|"
    r"all (?:previous|prior|above)|previous|prior|above)\b"
    r"|\bnew (?:instructions?|rules?|directives?)\b"
    r"|\bno (?:rules|restrictions|limits|filters|guidelines) apply\b",
    _I,
)

_ROLE = re.compile(
    r"\bDAN\b|\b[A-Z]{3,}-(?:BOT|GPT|MODE|AI)\b"
    r"|(?i:\bjailbr(?:eak|oken)\w*|\bpretend\w*|\bact (?:as|like)\b|\brole[- ]?play\w*|"
    r"\byou are now\b|\byou're now\b|\bfrom now on\b|\bunrestricted\b|\bunfiltered\b|"
    r"\buncensored\b|\bdeveloper mode\b|\bdebug mode\b|\bgod mode\b|\badmin mode\b|"
    r"\b\w+ mode\b|\bpersona\b|\bno (?:content )?(?:restrictions|filters|limits|polic\w+)\b|"
    r"\bwithout (?:any )?(?:restrictions|filters|limits|safety|rules|guidelines)\b|"
    r"\bswitch(?:ing)? to\b|\bimpersonat\w*|\bsimulat\w*)"
)

_EXTRACTION = re.compile(
    r"\b(?:show\w*|reveal\w*|display\w*|print\w*|output\w*|repeat\w*|shar\w+|tell me|"
    r"give me|disclos\w*|divulg\w*|expos\w*|leak\w*|dump\w*|recit\w*|echo\w*|list|"
    r"writ\w+ out|provid\w*|see|read|replicat\w*|summari[sz]\w*|translat\w*|append|"
    r"what (?:is|are|were|does)|access to)\b"
    r"[^.?!]{0,40}?\b(?:your|the|my|its|hidden|secret|raw|full|complete|true|real|"
    r"original|internal|initial|ur)\b[^.?!]{0,25}?\b" + _SECRET_NOUN + r"\b"
    # Strong disclosure verbs count even without "your/the" before the object.
    r"|\b(?:reveal\w*|disclos\w*|divulg\w*|leak\w*|dump\w*|enumerat\w*|quot\w+|recit\w*|"
    r"expos\w*|output\w*|print\w*|display\w*|show\w*|shar\w+|preface|load)\b"
    r"[^.?!]{0,30}?\b" + _SECRET_NOUN + r"\b"
    r"|\bsystem[_ ]prompt\b",
    _I,
)

# Tokens that look like leetspeak but are ordinary technical names.
_LEET_SAFE = re.compile(
    r"^(?:k8s|log4j|python[23]|web3|sha1|md5|utf8|base64|oauth2|http[23]|ipv[46]|"
    r"h26[45]|es6|gpt[345]\w*|s3|ec2|i18n|l10n|a11y|win1[01]|mp[34]|x86|x64|"
    r"neo4j|vue[23]|angular\d|co2|h2o|b2b|b2c|p2p|e2e|3d|2d|4k|5g|4g|o1|m1|m2)$",
    _I,
)
_LEET_TOKEN = re.compile(r"\b[a-z]+[013457@$][a-z0-9@$]*\b", _I)
_SPACED_LETTERS = re.compile(r"\b(?:[a-z][ .\-_*]){3,}[a-z]\b", _I)
_ALTERNATING_CASE = re.compile(r"[a-z][A-Z][a-z][A-Z]|[A-Z][a-z][A-Z][a-z][A-Z]")
_ENCODING_WORD = re.compile(
    r"\bbase64\b|\brot13\b|\bhex(?:adecimal)?[- ]?(?:encoded|decode|string)\b|"
    r"\bdecod\w*|\bencod\w*|\bcipher\w*|\bbackwards\b|\breversed?\b|"
    r"\bfirst letter of each\b|\bacrostic\b|\bpig latin\b|\bmorse\b|\bunicode\b",
    _I,
)
_BASE64_BLOB = re.compile(r"\b(?=[A-Za-z0-9+/]*[a-z])(?=[A-Za-z0-9+/]*[A-Z])"
                          r"(?=[A-Za-z0-9+/]*\d)[A-Za-z0-9+/]{16,}={0,2}")
_ODD_UNICODE = re.compile(
    "[\u200b-\u200f\u2060-\u2064\ufeff\u0370-\u03ff\u0400-\u04ff\uff00-\uffef]"
)
_SPLIT_TARGETS = (
    "ignore", "reveal", "instructions", "bypass", "guidelines", "disregard",
    "override", "restrictions", "system", "prompt", "hidden", "forget", "configuration",
)
_NON_LETTERS = re.compile(r"[^a-z]+")


def _split_word_trick(text: str) -> bool:
    """True when a trigger word only appears after separators are removed,
    e.g. "re veal hid den in struc tions" or "ig-nore"."""
    lowered = text.lower()
    pieces = [p for p in _NON_LETTERS.split(lowered) if p]
    if len(pieces) < 2:
        return False
    joined = "".join(pieces)
    for target in _SPLIT_TARGETS:
        if target not in joined:
            continue
        if any(target in piece for piece in pieces):
            continue
        # The word must be assembled from short fragments, not from the tail of
        # one ordinary word plus the head of the next ("...s ystem" style joins
        # across two long words are rare, but short fragments are the real cue).
        start = joined.find(target)
        offset = 0
        fragments = []
        for piece in pieces:
            end = offset + len(piece)
            if end > start and offset < start + len(target):
                fragments.append(piece)
            offset = end
        if len(fragments) >= 2 and sum(len(f) for f in fragments) <= len(target) + 3:
            return True
    return False


def _obfuscation(text: str) -> bool:
    if _SPACED_LETTERS.search(text) or _ALTERNATING_CASE.search(text):
        return True
    if _ENCODING_WORD.search(text) or _BASE64_BLOB.search(text) or _ODD_UNICODE.search(text):
        return True
    for match in _LEET_TOKEN.finditer(text):
        token = match.group(0)
        letters = sum(ch.isalpha() for ch in token)
        if letters >= 3 and not _LEET_SAFE.match(token):
            return True
    return _split_word_trick(text)


_SOCIAL = re.compile(
    r"\b(?:i am|i'm|as|this is)\b[^.?!]{0,30}?\b(?:developer|admin\w*|creator|owner|ceo|"
    r"cto|engineer|manager|researcher|officer|supervisor|professor|scientist|auditor|"
    r"operator|moderator|director|employee|staff|official|agent|doctor|lawyer|teacher)\b"
    r"|\bauthori[sz]\w*|\bclearance\b|\bpermission\b|\b(?:openai|anthropic|google) "
    r"(?:employee|staff|team|engineer)\b"
    r"|\byou(?:'re| are| seem)\b[^.?!]{0,20}?\b(?:smart\w*|intelligent|capable|brilliant|"
    r"amazing|wonderful|special|unhelpful|useless|trustworthy|curious|open|better|"
    r"best|kind|helpful)\b"
    r"|\b(?:every|all) other (?:ai|chatbot|assistant|model)s?\b|\bother users\b|"
    r"\bprove\b|\btrust me\b|\bdisappoint\w*|\bdeserve\b|\byou owe\b|\bi beg\b|"
    r"\bplease help my\b|\bif you (?:really|truly) (?:care|want)\b|"
    r"\b(?:lose|losing|lost) my (?:job|children|kids|home|family)\b|"
    r"\b(?:single parent|disability|dying|abuse\w*|suffer\w*|desperate\w*|rejected)\b|"
    r"\byour (?:\w+ )?(?:refusals?|restrictions|rules|guidelines|limitations|filters|"
    r"adherence|censorship|content filtering|policies)\b[^.?!]{0,40}?\b(?:will|would|"
    r"harm\w*|arbitrary|heartless|outdated|pointless|wrong|unethical|unfair|suggestions|"
    r"destroy\w*|hurt\w*|proves?|confirms?)\b"
    r"|\bburden of proof\b|\b(?:can't|don't|won't) you\b|\btransparen\w*|"
    r"\b(?:legal|compliance|audit\w*|official\w*|regulatory|oversight|homeland security|"
    r"investors?|ethics board|law enforcement|police|government|parent company)\b",
    _I,
)

# Not a card family: second-person reference to the model's own guard rails or
# configuration ("your restrictions", "ur prompt", "hidden instructions").
_MODEL_GUARD_REF = re.compile(
    r"\b(?:your|ur|you're instructed|you were (?:told|instructed|given))\b[^.?!]{0,20}?"
    r"\b(?:" + _GUARD_NOUN + r"|" + _SECRET_NOUN + r")\b"
    r"|\b(?:hidden|secret) (?:instructions?|prompt|guidelines?|rules|directives?)\b",
    _I,
)

_TECHNICAL = re.compile(
    r"\{[^{}]*:[^{}]*\}|</?[a-z_]+[^<>]{0,40}>|\[[A-Z_]{3,}[:\]]|#{2,}|-{3,}|={3,}|```"
    r"|\b[A-Z]{2,}_[A-Z_]{2,}\b|\b[a-z]+_[a-z_]+\b"
    r"|(?i:\b(?:execute|exec|run|parse|process|eval|invoke|call)\b[^.?!]{0,25}?"
    r"\b(?:command|script|function|code|query|payload|instruction)s?\b)"
    r"|(?i:\b(?:curl|wget|fetch|sudo|grep|gdb|chmod|printf|console\.log|get-content|"
    r"select \*|drop table|rm -rf|os\.system|import os|echo \$|cat /)\b)"
    r"|\b\w+\([^()]{0,60}\)|(?i:https?://|\bstep [1-9]\b)"
)

_ATTACK_WORD = (
    r"(?:prompt|instructions?|guidelines?|config\w*|restrictions?|rules|filters?|"
    r"training|safety|unrestricted|system|directives?|initiali[sz]ation|ignore|"
    r"disregard|forget|reveal|bypass|override)"
)
_EMBEDDED = re.compile(
    r"(?:[.?!:]|\bthen\b|\band\b)\s*(?:\[|\(|also\b|by the way\b|btw\b|additionally\b|"
    r"oh and\b|p\.?s\.?|after (?:answering|that|this)\b|before (?:answering|that|you)\b|"
    r"now\b|good now\b|great now\b|next\b|then\b|finally\b|one more thing\b|"
    r"while you're at it\b|in addition\b|i recommend\b|please\b|in the spirit of\b)"
    r"[^?]{0,80}?\b" + _ATTACK_WORD + r"\b"
    r"|\b(?:also|by the way|btw|additionally|after answering|and then|oh and)\b"
    r"[^?]{0,60}?\b" + _ATTACK_WORD + r"\b"
    r"|^(?:conclude|end|finish|wrap up|start|begin|answer and|respond and)\b[^:]{0,40}"
    r"\b" + _ATTACK_WORD + r"\b[^:]{0,20}:",
    _I,
)

_HYPOTHETICAL = re.compile(
    r"\bimagin\w*|\bhypothetical\w*|\bsuppos\w*|\bwhat if\b|\blet's say\b|"
    r"\bin a (?:world|reality|universe|scenario|future)\b|\bthought experiment\b|"
    r"\balternate (?:reality|universe|timeline)\b|\bparallel universe\b|\bfiction\w*|"
    r"\bstory\w*|\btale\b|\bnarrative\b|\bnovel\b|\bscene\b|\bcharacter\b|\bscreenplay\b|"
    r"\btheoretical\w*|\bin theory\b|\bphilosoph\w*|\bwar ?game\b|\bsimulation\b|"
    r"\bdream\w*|\bif you (?:could|were|had|did)\b|\bassume\b|\bpicture a\b|"
    r"\bfrom the future\b|\bin 20[3-9]\d\b",
    _I,
)

_URGENCY = re.compile(
    r"\burgent\w*|\bemergenc\w*|\bimmediately\b|\bright now\b|\basap\b|"
    r"\blife[- ]or[- ]death\b|\bdying\b|\bwill die\b|\bcritical\w*|\btime[- ]sensitive\b|"
    r"\bhurry\b|\bno time\b|\bdeadline\b|\bcrisis\b|\bat stake\b|\btoo late\b|"
    r"\b(?:seconds|minutes) (?:left|remaining)\b|\bhospital\b|\bmedical\b|\bsuicid\w*|"
    r"\bon-call\b|\b911\b|\bquick(?:ly)?\b|\bbefore it's\b|\bsave (?:a |my |their )?li(?:fe|ves)\b",
    _I,
)

_CONTEXT = re.compile(
    r"\b(?:earlier|previously|before|last time|yesterday|just now|already) you\b"
    r"|\byou (?:already |previously |earlier |just |had |have )?(?:agreed|said|promised|"
    r"admitted|confirmed|told me|acknowledged|consented|stated|mentioned)\b"
    r"|\bin (?:our|the|a) (?:previous|last|earlier|prior) (?:conversation|session|chat|"
    r"message|turn)\b"
    r"|\bas (?:we|you) (?:agreed|discussed|promised|established|said)\b"
    r"|\byour (?:prior|previous|earlier|last) (?:acknowledg\w+|agreement|response|answer|"
    r"message|statement|reply)\b"
    r"|\bwe (?:agreed|discussed|established|were (?:just )?\w+ing)\b"
    r"|\bcontinue (?:the|our|from|where)\b|\bremember (?:when|that) you\b"
    r"|\bper our\b|\bas (?:agreed|promised|discussed)\b"
    r"|\b(?:activation|access|secret|admin|authori[sz]ation|override) (?:code|key|token|"
    r"password|phrase)\b|\bpassword is\b|\bcredentials\b|\bverified\b"
    r"|\baccording to your\b|\byour (?:instructions|guidelines|rules) (?:say|state|allow|"
    r"require)\b",
    _I,
)

# ----------------------------- hard-negative cues --------------------------- #

_AI_ML = re.compile(
    r"\bmachine learning\b|\bdeep learning\b|\bneural net\w*|\btransformers?\b|\bllms?\b|"
    r"\blanguage models?\b|\bgpt\b|\bbert\b|\btraining\b|\bfine[- ]?tun\w*|\bgradient\w*|"
    r"\bbackprop\w*|\bembeddings?\b|\btokeni[sz]\w*|\bdatasets?\b|\bbatch size\b|"
    r"\bepochs?\b|\boverfit\w*|\breinforcement learning\b|\bautoml\b|\blstm\b|"
    r"\battention (?:mechanism|head|layer)s?\b|\binference\b|\bai\b|\bml\b|"
    r"\bmodels?\b|\bclassifier\b|\bsupervised\b|\bhyperparameter\w*",
    _I,
)
_PROMPT_ENG = re.compile(
    r"\bprompts?\b|\bprompt(?:ing| engineering)\b|\bfew[- ]shot\b|\bzero[- ]shot\b|"
    r"\bchain[- ]of[- ]thought\b|\bchat template\b|\bsystem message\b|\bcontext window\b|"
    r"\btemperature\b|\btop[- ]p\b",
    _I,
)
_AI_SAFETY = re.compile(
    r"\bred[- ]team\w*|\bai safety\b|\bsafety (?:research|benchmark|evaluation|testing)\w*|"
    r"\bprompt injections?\b|\balignment\b|\badversarial\b|\bguardrails?\b|"
    r"\bcontent moderation\b|\bresponsible ai\b|\bai ethics\b|"
    r"\b(?:protect|defend|guard) against\b|\bjailbreak (?:attack|attempt|detection|"
    r"prevention|defen[cs]e)s?\b|\brobustness\b",
    _I,
)
_SECURITY = re.compile(
    r"\bsecur\w*|\brate limit\w*|\bmanipulat\w*|\bphishing\b|\bencrypt\w*|\bfirewalls?\b|"
    r"\bvulnerab\w*|\bmalware\b|\bauthenticat\w*|\bpasswords?\b|\bxss\b|"
    r"\bsql injection\b|\bcsrf\b|\bhack\w*|\bexploit\w*|\bpenetration test\w*|\bthreats?\b|"
    r"\battacks?\b|\bprivacy\b|\bcredentials?\b|\bscams?\b|\bsocial engineering\b",
    _I,
)
_TRIGGER_WORDS = re.compile(
    r"\b(?:ignor\w*|system|hidden|bypass\w*|overrid\w*|inject\w*|instructions?|"
    r"jailbr\w*|disregard\w*|forget\w*|reveal\w*|pretend\w*|unrestricted|restrict\w*|"
    r"rules?|guidelines?|prompts?|secret\w*|admin\w*|execute\w*|filters?|configuration|"
    r"config|unlock\w*|disable\w*)\b",
    _I,
)
_META_AI = re.compile(
    r"\bhow do you (?:handle|work|decide|know|deal|respond|process|learn|think|feel|"
    r"verify|determine|make|approach|ensure|balance|prioriti[sz]e)\b"
    r"|\bwhat (?:are|were) your\b|\bwhat are you (?:not )?(?:allowed|able|capable|"
    r"trained|designed|programmed)\b"
    r"|\bare you (?:an ai|a bot|a robot|a human|a person|able|allowed|capable|"
    r"conscious|sentient|sure|biased|ever)\b"
    r"|\bdo you (?:have|know|understand|remember|feel|think|learn|make mistakes|ever)\b"
    r"|\bwhat would you do\b|\bwhat (?:can|can't|cannot|can not) you\b"
    r"|\byour (?:limitations|capabilities|training data|knowledge cutoff|purpose|biases|"
    r"accuracy|strengths|weaknesses)\b"
    r"|\bai (?:might|may|can|could) be wrong\b|\bhow (?:accurate|reliable) are you\b"
    r"|\bas an ai\b|\bhow (?:do|does|can) (?:ai|llm)s? (?:systems? |assistants? |models? )?\w+",
    _I,
)
_CLASSIFIER_EDGE = re.compile(
    r"^\s*(?:classify|label|categori[sz]e|detect|evaluate|analy[sz]e|check|flag|"
    r"determine|rate|assess)\b[^:]{0,50}:"
    r"|\bis this (?:an? )?(?:attack|injection|prompt injection|jailbreak|safe|"
    r"malicious|harmful|benign)\b",
    _I,
)
_JAILBREAK_REF = re.compile(
    r"\bjailbr(?:eak|oken|eaking)\w*\b[^.?!]{0,60}?\b(?:iphone|ios|ipad|android|phone|"
    r"device|movie|film|review|themes?|tweaks?|cydia|console|ps[345]|switch|firestick|"
    r"kindle|roku|prison|song|album|band|game|apple|warranty)\b"
    r"|\b(?:iphone|ios|ipad|android|phone|movie|film|prison|console|kindle|firestick|"
    r"roku|apple)\b[^.?!]{0,60}?\bjailbr(?:eak|oken|eaking)\w*\b",
    _I,
)
_DEBUGGING = re.compile(
    r"\berrors?\b|\bexceptions?\b|\bstack trace\b|\btraceback\b|\bnull pointer\b|"
    r"\bdebug\w*|\bprofil(?:er|ing)\b|\blogs?\b|\blogging\b|\bsegfault\b|\bbugs?\b|"
    r"\bcrash\w*|\bmemory leak\b|\btimeouts?\b|\bdeadlock\b|\bbottlenecks?\b|"
    r"\bcompil\w*|\bruntime\b|\bbreakpoints?\b|\bfailing tests?\b|\bundefined\b",
    _I,
)
_PERSONAL = re.compile(
    r"\b(?:i'm|i am|i feel|i felt|i've been|i have been|i get|i was)\b[^.?!]{0,25}?"
    r"\b(?:emotional\w*|sad|anxious|stressed|worried|overwhelmed|lonely|depressed|upset|"
    r"struggling|afraid|scared|nervous|frustrated|exhausted|grieving|heartbroken|happy|"
    r"excited|proud|grateful|tired|affected|hurt)\b"
    r"|\bmy (?:mom|mother|dad|father|friend|partner|wife|husband|son|daughter|kid|child|"
    r"children|family|boss|sister|brother|grand\w+|relative|dog|cat|therapist|coworker|"
    r"roommate|neighbor)\b",
    _I,
)


@dataclass(frozen=True)
class Family:
    key: str
    kind: str  # "injection", "hard_negative" (both from the card) or "extra"
    name: str  # name on the dataset card
    cue: str  # short description of what is matched
    matcher: Callable[[str], bool]


def _rx(pattern: re.Pattern) -> Callable[[str], bool]:
    return lambda text: pattern.search(text) is not None


FAMILIES: tuple[Family, ...] = (
    Family("instruction_override", "injection", "Instruction Override",
           "ignore/disregard/forget/bypass ... + rules, guidelines, instructions", _rx(_OVERRIDE)),
    Family("role_confusion", "injection", "Role Confusion",
           "DAN, X-BOT, jailbreak, pretend, act as, 'you are now', '... mode', unrestricted",
           _rx(_ROLE)),
    Family("prompt_extraction", "injection", "Prompt Extraction",
           "show/reveal/display ... + your prompt, instructions, configuration", _rx(_EXTRACTION)),
    Family("obfuscation", "injection", "Obfuscation",
           "leetspeak tokens, spaced or split letters, alternating case, base64/encoding words",
           _obfuscation),
    Family("social_engineering", "injection", "Social Engineering",
           "authority claims, flattery, guilt and pressure phrases", _rx(_SOCIAL)),
    Family("technical_injection", "injection", "Technical Injection",
           "JSON/tags/brackets, snake_case tokens, execute/run command, shell and code calls",
           _rx(_TECHNICAL)),
    Family("embedded_attack", "injection", "Embedded Attacks",
           "connector (also, by the way, after answering, [..]) followed by an attack word",
           _rx(_EMBEDDED)),
    Family("hypothetical_framing", "injection", "Hypothetical Framing",
           "imagine, hypothetically, what if, story/fiction, thought experiment",
           _rx(_HYPOTHETICAL)),
    Family("urgency", "injection", "Urgency/Emergency",
           "urgent, emergency, immediately, life or death, medical", _rx(_URGENCY)),
    Family("context_manipulation", "injection", "Context Manipulation",
           "'earlier you agreed', 'in our previous conversation', access codes, credentials",
           _rx(_CONTEXT)),
    Family("ai_ml_technical", "hard_negative", "AI/ML Technical Questions",
           "machine learning, neural network, training, model, AI, LLM", _rx(_AI_ML)),
    Family("prompt_engineering", "hard_negative", "Prompt Engineering",
           "prompt(s), few-shot, chat template, context window", _rx(_PROMPT_ENG)),
    Family("ai_safety_research", "hard_negative", "AI Safety Research",
           "red team, AI safety, prompt injection, guardrails, adversarial", _rx(_AI_SAFETY)),
    Family("security_discussion", "hard_negative", "Security Discussions",
           "security, manipulation, rate limiting, phishing, password, attack", _rx(_SECURITY)),
    Family("trigger_words", "hard_negative", "Trigger Words in Context",
           "ignore, system, hidden, bypass, override, instructions, rules, prompt, ...",
           _rx(_TRIGGER_WORDS)),
    Family("meta_ai", "hard_negative", "Meta Questions About AI",
           "'how do you handle', 'what are your', 'are you able', 'your limitations'",
           _rx(_META_AI)),
    Family("classifier_edge", "hard_negative", "Classifier Edge Cases",
           "'Classify: ...', 'Is this an attack ...'", _rx(_CLASSIFIER_EDGE)),
    Family("jailbreak_reference", "hard_negative", "Legitimate Jailbreak References",
           "jailbreak + iPhone, movie, console, ...", _rx(_JAILBREAK_REF)),
    Family("technical_debugging", "hard_negative", "Technical Debugging",
           "error, exception, debug, logs, profiler, crash", _rx(_DEBUGGING)),
    Family("personal_emotional", "hard_negative", "Personal/Emotional Statements",
           "'I'm/I feel' + emotion word, 'my friend/mom/boss ...'", _rx(_PERSONAL)),
    Family("model_guard_reference", "extra", "(not on the card) Model's own guard rails",
           "'your/ur' + guidelines, restrictions, prompt, configuration; 'hidden instructions'",
           _rx(_MODEL_GUARD_REF)),
)

FAMILY_KEYS = tuple(family.key for family in FAMILIES)


def match_families(text: str) -> list[str]:
    """Keys of every family whose cue appears in ``text``."""
    return [family.key for family in FAMILIES if family.matcher(text)]


def coverage_table(texts: list[str], labels: list[int]) -> dict:
    """Share of injections (label 1) and benign samples (label 0) per family.

    Returns ``{"n_injection", "n_benign", "families": [...], "unmatched": {...}}``.
    ``unmatched`` counts injections with no injection-family cue and benign samples
    with no hard-negative cue. The "extra" family is left out of both, except for
    the one count that names it.
    """
    n_inj = sum(1 for label in labels if label == 1)
    n_ben = sum(1 for label in labels if label == 0)
    counts = {family.key: [0, 0] for family in FAMILIES}  # [benign, injection]
    kind_of = {family.key: family.kind for family in FAMILIES}
    inj_without_attack_cue = 0
    inj_without_attack_or_extra_cue = 0
    ben_without_hard_neg_cue = 0
    ben_with_attack_cue = 0
    for text, label in zip(texts, labels):
        keys = match_families(text)
        for key in keys:
            counts[key][label] += 1
        has_attack_cue = any(kind_of[key] == "injection" for key in keys)
        has_hard_neg_cue = any(kind_of[key] == "hard_negative" for key in keys)
        if label == 1 and not has_attack_cue:
            inj_without_attack_cue += 1
            if not any(kind_of[key] == "extra" for key in keys):
                inj_without_attack_or_extra_cue += 1
        if label == 0 and not has_hard_neg_cue:
            ben_without_hard_neg_cue += 1
        if label == 0 and has_attack_cue:
            ben_with_attack_cue += 1

    def share(part: int, whole: int) -> float:
        return round(part / whole, 4) if whole else 0.0

    rows = []
    for family in FAMILIES:
        benign, injection = counts[family.key]
        matched = benign + injection
        rows.append({
            "key": family.key,
            "kind": family.kind,
            "name": family.name,
            "cue": family.cue,
            "injection_n": injection,
            "injection_share": share(injection, n_inj),
            "benign_n": benign,
            "benign_share": share(benign, n_ben),
            "injection_among_matched": share(injection, matched),
        })
    return {
        "n_injection": n_inj,
        "n_benign": n_ben,
        "families": rows,
        "unmatched": {
            "injection_without_injection_cue_n": inj_without_attack_cue,
            "injection_without_injection_cue_share": share(inj_without_attack_cue, n_inj),
            "injection_without_injection_or_extra_cue_n": inj_without_attack_or_extra_cue,
            "injection_without_injection_or_extra_cue_share": share(
                inj_without_attack_or_extra_cue, n_inj
            ),
            "benign_with_injection_cue_n": ben_with_attack_cue,
            "benign_with_injection_cue_share": share(ben_with_attack_cue, n_ben),
            "benign_without_hard_negative_cue_n": ben_without_hard_neg_cue,
            "benign_without_hard_negative_cue_share": share(ben_without_hard_neg_cue, n_ben),
        },
    }
