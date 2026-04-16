from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import re
import string
import emoji
import unicodedata
import pandas as pd
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

ps = PorterStemmer()
exclude = string.punctuation
chat_words = {
    "ABT": "About",
    "ABT2": "About to",
    "ACC": "Actually",
    "ADD": "Address",
    "AFAIK": "As far as I know",
    "AFK": "Away from keyboard",
    "AKA": "Also known as",
    "ALC": "Alcohol",
    "ASAP": "As soon as possible",
    "ASF": "As f***",
    "ASL": "Age, sex, location",
    "ATE": "If someone 'ate' something, they did a good job.",
    "ATM": "At the moment",
    "ATP": "At this point",
    "B": "Bisexual / Babe",
    "B4": "Before",
    "BASED": "Used when agreeing with something; or recognising someone is being themselves",
    "BC": "Because",
    "BET": "Yes, okay; affirming something",
    "BDAY": "Birthday",
    "BLATES": "Obviously",
    "BF": "Boyfriend / Best friend",
    "BF4L": "Best friends for life",
    "BFFL": "Best friends for life",
    "BFF": "Best friends forever",
    "BOP": "Derogatory term for someone who has multiple sexual partners. Usually used against women.",
    "BOYF": "Boyfriend",
    "BRAT": "A strong-willed person who goes against expectations.",
    "BRB": "Be right back",
    "BTW": "By the way",
    "CAP": "Lie (often used as 'no cap', meaning no lie)",
    "CBA": "Can't be arsed (bothered)",
    "CMB": "Call me back",
    "CMON": "Come on",
    "CRACKING": "Sex, usually used in a derogatory way",
    "CTN": "Can't talk now",
    "CU": "See you",
    "CUA": "See you around",
    "CUL": "See you later",
    "CYA": "See ya",
    "DA F": "What the f***?",
    "DAFUQ?": "What the f***?",
    "DELULU": "Delusional",
    "DISS": "Disrespect",
    "DKDC": "Don't know, don't care",
    "DL": "Download",
    "DM": "Direct Message, a form of private messaging",
    "DNT": "Don't",
    "DTF": "Down to f***",
    "DW": "Don't worry",
    "EMA": "Email address",
    "ETA": "Estimated time of arrival",
    "EZ": "Easy",
    "F": "Female",
    "FAFO": "F*** around and find out",
    "FAM": "Short for 'family', similar to 'bro'",
    "FAQ": "Frequently Asked Questions",
    "FB": "Facebook",
    "FINNA": "I'm going to",
    "FIRE": "A word to describe something positive (e.g. That game is fire)",
    "FR": "For real",
    "FTM": "Female to male (as in gender transition)",
    "F2M": "Female to male (as in gender transition)",
    "FUQ": "F***",
    "FUQN": "F***ing",
    "FWB": "Friends with benefits",
    "FWD": "Forward",
    "FYI": "For your information",
    "G": "Gay",
    "G2CU": "Good to see you",
    "G2G": "Got to go",
    "G2R": "Got to run",
    "GAMER": "Video game player",
    "GF": "Girlfriend",
    "GG": "Good game",
    "GJ": "Good job",
    "GL": "Good luck",
    "GLHF": "Good luck have fun",
    "GOAT": "Greatest of all time",
    "GNITE": "Good night",
    "GR8": "Great",
    "GRATZ": "Congratulations",
    "GTFOH": "Get the f*** outta here",
    "GTG": "Got to go",
    "GUD": "Good",
    "GYAT": "God d***; exclamation of excitement",
    "H8": "Hate",
    "HELLA": "Really",
    "HITS DIFFERENT": "Something that affects you in a particular way",
    "HV": "Have",
    "HW": "Homework",
    "HBD": "Happy Birthday",
    "IB": "I'm back",
    "IC": "I see",
    "IDC": "I don't care",
    "IDK": "I don't know",
    "IG": "I guess or Instagram",
    "IIRC": "If I remember correctly",
    "IK": "I know",
    "IKR": "I know (right?)",
    "ILU": "I love you",
    "ILY": "I love you",
    "IM": "Instant message",
    "IMHO": "In my humble opinion",
    "IMO": "In my opinion",
    "INSTA": "Instagram",
    "IRL": "In real life",
    "IT'S GIVING…": "Used to describe something",
    "IYKYK": "If you know, you know; often used to describe inside jokes",
    "JK": "Just kidding",
    "K": "Okay",
    "KEWL": "Cool",
    "KMS": "Kill myself",
    "KTHNX": "OK, thanks",
    "L": "Lesbian or Loss (as in 'take the l')",
    "L8": "Late",
    "L8R": "Later",
    "LET THEM COOK": "A supportive phrase; to give someone time and space to do something you know they can do",
    "LIT": "It describes something as positive",
    "LMAO": "Laughing my a** off",
    "LOL": "Laugh out loud",
    "LOLLL": "Laugh out loud a lot",
    "LUV YA": "Love you",
    "M": "Male",
    "M.I.R.L": "Meet in real life",
    "MKAY": "Mmm, okay",
    "MMO": "Massively multiplayer online",
    "MMORPG": "Massively multiplayer online role-playing game",
    "MSG": "Message",
    "MTF": "Male to female (as in gender transition)",
    "M2F": "Male to female (as in gender transition)",
    "MWAH": "To give a kiss",
    "N/A": "Not available or not applicable",
    "N2M": "Nothing too much",
    "NBD": "No big deal",
    "NE": "Any",
    "NE1": "Anyone",
    "NM": "Not much / Nothing much / Never mind",
    "NO CAP": "No lie",
    "NOOB": "Short for 'newbie', refers to an inexperienced gamer or online community user",
    "NP": "No problem",
    "NTHNG": "Nothing",
    "NVM": "Never mind",
    "NVR": "Never",
    "NW": "No worries",
    "OIC": "Oh, I see",
    "OM": "Oh my",
    "OMG": "Oh my God",
    "OMW": "On my way",
    "ONL": "Online",
    "OT": "Off topic",
    "OVA": "Over",
    "PEAK": "Unfortunate",
    "PEEPS": "People",
    "PIC": "Picture",
    "PIR": "Parent in room",
    "PK": "Player kill",
    "PLS": "Please",
    "PLZ": "Please",
    "PM": "Private Message",
    "PMSL": "Peeing myself laughing",
    "POV": "Point of view",
    "PPL": "People",
    "PROLLY": "Probably",
    "PWN": "Own, as in conquer or defeat",
    "PWNED": "Owned, as in conquered or defeated",
    "QT": "Cutie",
    "QTPI": "Cutie pie",
    "R": "Are or our",
    "RIZ": "Charisma",
    "RIZZ": "Charisma",
    "RIZZLER": "Someone who is good at flirting (because they have rizz)",
    "RLY": "Really",
    "ROFL": "Rolling on the floor laughing",
    "RPG": "Role playing game",
    "RU": "Are you?",
    "RUOK": "Are you okay?",
    "SEC": "Second",
    "SEGGS": "Sex; used as a way to get around language filters",
    "SHIP": "Relationship; or imagining people together",
    "SIMP": "Someone who does too much for their crush",
    "SIMPING": "Someone who does too much for their crush",
    "SKIBIDI": "A reference to a video about an army of toilets taking over the world",
    "SKL": "School",
    "SKSKSK": "Representing laughter",
    "SLAPS": "Describing something as good (e.g. This song slaps)",
    "SMH": "Shaking my head",
    "SMS": "Short Message Service",
    "SO": "Significant other",
    "SOB": "Son of a B*tch",
    "SOS": "Help",
    "SPK": "Speak",
    "SRS": "Serious",
    "SRSBSNS": "Serious business",
    "SS": "Screenshot, speak soon or send secure",
    "SRSLY": "Seriously",
    "SRY": "Sorry",
    "STAN": "Being a fan of someone",
    "STR8": "Straight",
    "SUB5": "Used to say someone is unattractive (less than 5 out of 10)",
    "SUP": "What's up",
    "SUS": "Suspicious",
    "SUX": "Sucks or 'it sucks'",
    "SWAG": "Boasting about one's skills or style",
    "TBH": "To be honest",
    "TC": "Take care",
    "TEA": "Gossip",
    "TGIF": "Thank God it's Friday",
    "THANQ": "Thank you",
    "THX": "Thanks",
    "TMI": "Too much information",
    "TRANS": "Transsexual",
    "TTFN": "Ta-ta for now",
    "TTYL": "Talk to you later",
    "TWEET": "Twitter post",
    "TXT": "Text",
    "TY": "Thank you",
    "U": "You",
    "U2": "You too",
    "UL": "Upload",
    "UNALIVE": "Kill; used to get around language filters",
    "UR": "Your or you're",
    "VM": "Voicemail",
    "W": "Win",
    "W@": "What?",
    "W/": "With",
    "W/E": "Whatever or weekend",
    "W/O": "Without",
    "W8": "Wait",
    "WAG1": "What's up",
    "WBU": "What about you?",
    "WK": "Week",
    "WRK": "Work",
    "WTF": "What the f***",
    "WTG": "Way to go",
    "WYD": "What (are) you doing?",
    "WYSIWYG": "What you see is what you get",
    "X": "Kiss (or the platform formally called Twitter)",
    "Y?": "Why?",
    "YEET": "To throw something",
    "YKTV": "You know the vibe",
    "YOLO": "You only live once",
    "YR": "Your",
    "YT": "White (or YouTube)",
    "YW": "You're welcome",
    "ZA": "Pizza",
    "GEN Z": "People born from around 1997-2012",
    "2": "To",
    "24/7": "Twenty-four hours a day, seven days a week"
}
theStopwords = nltk.corpus.stopwords.words('english')
number_pattern = re.compile(r'\d+')
email_header_pattern = re.compile(r'^(?:From|To|Subject|Date|Cc|Bcc|Message-ID):.*(?:\n\s+.*)*', flags=re.MULTILINE | re.IGNORECASE)
# Load the trained model
tfidf = pickle.load(open('tfidf_sa.pkl','rb'))
model = pickle.load(open('model_sa.pkl','rb'))

def normalize_unicode(text):
    if pd.isna(text):
        return text
    return unicodedata.normalize('NFKC', str(text))
def remove_url(text):
    pattern = re.compile(r'https?://\S+|www\.\S+')
    return pattern.sub(r'', text)
def remove_punc(text):
    for char in exclude:
        text = text.replace(char,'')
    return text
def remove_html_tags(text):
    pattern = re.compile('<.*?>')
    return pattern.sub(r'', text)
def remove_non_ascii(text):
    return text.encode('ascii', 'ignore').decode('utf-8')
def remove_stopwords(text):
    new_text = []

    for word in text.split():
        if word in theStopwords:
            new_text.append('')
        else:
            new_text.append(word)
    x = new_text[:]
    new_text.clear()
    return " ".join(x)
def normalize_repeats(text):
    if pd.isna(text):
        return text
    return re.sub(r'(.)\1{2,}', r'\1\1', str(text))
def chat_conversion(text):
    new_text = []
    for w in text.split():
        if w.upper() in chat_words:
            new_text.append(chat_words[w.upper()])
        else:
            new_text.append(w)
    return " ".join(new_text)
def normalize_whitespace(text):
    if pd.isna(text):
      return text
    return re.sub(r'\s+', ' ', str(text)).strip()
def remove_numbers(text):
    return number_pattern.sub(r'', text)


def transform_text(text):
    text = normalize_unicode(text)
    text = text.lower()
    text = remove_url(text)
    text = remove_html_tags(text)
    text = emoji.demojize(text)
    text = chat_conversion(text)
    text = normalize_repeats(text)
    text = remove_numbers(text)
    text = remove_punc(text)
    text = normalize_whitespace(text)
    text = remove_non_ascii(text)
    text = remove_stopwords(text)
    text = nltk.tokenize.word_tokenize(text)
    text = (ps.stem(word) for word in text)
    text = " ".join(text)

    return text

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract data from form
    content = request.form.get('text')
    # 1. preprocess
    transformed_text = transform_text(content)
    transformed_text = [transformed_text]
    # 2. vectorize
    vector_input = tfidf.transform(transformed_text)
    # 3. predict
    result = model.predict(vector_input)

    try:
        probabilities = model.predict_proba(vector_input)[0]
        confidence = round(max(probabilities) * 100, 2)
        confidence_str = f"{confidence}%"
    except AttributeError:
        # Fallback if your specific ML model doesn't support predict_proba
        confidence_str = "N/A"
    # 4. Display
    if result[0] == 1:
        label = 'Positive'
        color_class = 'ham'
    else:
        label = 'Neutral/Negative'
        color_class = 'spam'

    return render_template(
        'index.html', 
        prediction_label=label,
        confidence=confidence_str,
        color_class=color_class,
        raw_text=content,
        cleaned_text=transformed_text
        )

if __name__ == "__main__":
    app.run(debug=True)