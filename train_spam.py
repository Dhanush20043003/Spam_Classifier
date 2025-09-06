# train_spam.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
from pathlib import Path
import sys

# Paths
DATA_PATH = Path("data/spam.csv")
MODEL_PATH = Path("models/spam_model.pkl")

def create_sample_dataset():
    """Create a sample dataset if download fails"""
    print("📝 Creating sample dataset...")
    
    sample_data = [
        ['ham', "Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat..."],
        ['ham', "Ok lar... Joking wif u oni..."],
        ['spam', "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's"],
        ['ham', "U dun say so early hor... U c already then say..."],
        ['ham', "Nah I don't think he goes to usf, he lives around here though"],
        ['spam', "FreeMsg Hey there darling it's been 3 week's now and no word back! I'd like some fun you up for it still? Tb ok! XxX std chgs to send, £1.50 to rcv"],
        ['ham', "Even my brother is not like to speak with me. They treat me like aids patent."],
        ['ham', "As per your request 'Melle Melle (Oru Minnaminunginte Nurungu Vettam)' has been set as your callertune for all Callers. Press *9 to copy your friends Callertune"],
        ['spam', "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only."],
        ['spam', "Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with camera for Free! Call The Mobile Update Co FREE on 08002986030"],
        ['ham', "I'm gonna be home soon and i don't want to talk about this stuff anymore tonight, k? I've cried enough today."],
        ['spam', "SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575. Cost 150p/day, 6days, 16+ TsandCs apply Reply HL 4 info"],
        ['ham', "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010 T&C www.dbuk.net LCCLTD POBOX 4403LDNW1A7RW18"],
        ['ham', "I've been searching for the right words to thank you for this breather. I promise i wont take your help for granted and will fulfil my promise. You have been wonderful and a blessing at all times"],
        ['ham', "I HAVE A DATE ON SUNDAY WITH WILL!!"],
        ['spam', "XXXMobileMovieClub: To use your credit, click the WAP link in the next txt message or click here>> http://wap. XXX .mobi/bs. FREE Sex!"],
        ['ham', "Oh k...i'm watching here:)"],
        ['ham', "Eh u remember how 2 spell his name... Yes i did. He v naughty make until i v wet."],
        ['ham', "Fine if thats the way u feel. Thats the way its gota b"],
        ['spam', "England v Macedonia - dont miss the goals/team news. Txt ur national team to 87077 eg ENGLAND to 87077 Try:WALES, SCOTLAND 4txt/ü1.20 POBOXox36504W45WQ 16+"],
        ['ham', "Is that seriously how you spell his name?"],
        ['ham', "I'm going to try for 2 months ha ha only joking"],
        ['ham', "So ü pay first lar... Then when is da stock comin..."],
        ['ham', "Aft i finish my lunch then i go str down lor. Ard 3 smth lor. U finish ur lunch already?"],
        ['spam', "Hl!SuperdealalertU can get Nokia 7610 4 ONLY £2999! Save £100 onu can get it 2mrw on ur door step jst reply NOKIA or call 08002888812 skiptrouble?tx-stop"]
    ]
    
    # Create DataFrame
    df = pd.DataFrame(sample_data, columns=['v1', 'v2'])
    
    # Save to file
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"✅ Sample dataset created at {DATA_PATH}")

def download_dataset():
    """Download spam dataset if it doesn't exist"""
    import urllib.request
    import os
    
    if not DATA_PATH.exists():
        print("📥 Downloading spam dataset...")
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        
        # Try multiple sources
        urls = [
            "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
        ]
        
        success = False
        for url in urls:
            try:
                if url.endswith('.tsv'):
                    urllib.request.urlretrieve(url, 'temp.tsv')
                    # Convert TSV to CSV
                    df = pd.read_csv('temp.tsv', sep='\t', header=None, names=['v1', 'v2'])
                    df.to_csv(DATA_PATH, index=False)
                    os.remove('temp.tsv')
                    print(f"✅ Dataset downloaded and converted to {DATA_PATH}")
                    success = True
                    break
                else:
                    urllib.request.urlretrieve(url, DATA_PATH)
                    print(f"✅ Dataset downloaded to {DATA_PATH}")
                    success = True
                    break
            except Exception as e:
                print(f"Failed to download from {url}: {e}")
                continue
        
        if not success:
            print("❌ All download attempts failed. Creating sample dataset...")
            create_sample_dataset()

def train_naive_bayes():
    """Train Naive Bayes model"""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english", 
            lowercase=True,
            max_features=5000,
            ngram_range=(1, 2)
        )),
        ("nb", MultinomialNB())
    ])

def train_svm():
    """Train SVM model"""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english", 
            lowercase=True,
            max_features=5000,
            ngram_range=(1, 2)
        )),
        ("svm", SVC(kernel='rbf', probability=True, random_state=42))
    ])

def main():
    print("🚀 Starting Spam Email Classifier Training...")
    
    # Download dataset if needed
    download_dataset()
    
    # 1) Load data
    print("📖 Loading dataset...")
    try:
        df = pd.read_csv(DATA_PATH, encoding="latin-1")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        sys.exit(1)

    # 2) Clean data
    print("🧹 Cleaning data...")
    print(f"Available columns: {df.columns.tolist()}")
    
    # Keep only relevant columns (v1=label, v2=text)
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    elif 'label' in df.columns and 'text' in df.columns:
        df = df[["label", "text"]]
    elif 'label' in df.columns and 'message' in df.columns:
        df = df[["label", "message"]].rename(columns={"message": "text"})
    elif len(df.columns) >= 2:
        # Use first two columns as label and text
        df = df.iloc[:, [0, 1]].copy()
        df.columns = ["label", "text"]
        print(f"Using first two columns as label and text")
    else:
        print("❌ Dataset format not recognized. Need at least 2 columns.")
        sys.exit(1)

    # Clean labels
    df['label'] = df['label'].str.lower()
    label_map = {"ham": 0, "spam": 1}
    df = df[df["label"].isin(label_map.keys())].copy()
    df["label"] = df["label"].map(label_map)
    
    print(f"📊 Dataset info:")
    print(f"   Total messages: {len(df)}")
    print(f"   Ham messages: {len(df[df['label']==0])}")
    print(f"   Spam messages: {len(df[df['label']==1])}")
    print(f"   Spam percentage: {(df['label'].sum() / len(df)) * 100:.1f}%")

    # 3) Train/val split
    print("🔀 Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], 
        test_size=0.2, 
        random_state=42, 
        stratify=df["label"]
    )

    # 4) Train models
    models = {
        "Naive Bayes": train_naive_bayes(),
        "SVM": train_svm()
    }
    
    best_model = None
    best_accuracy = 0
    best_name = ""
    
    for name, model in models.items():
        print(f"\n🤖 Training {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Evaluate
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        
        print(f"   Accuracy: {acc:.4f}")
        
        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_name = name
    
    # 5) Detailed evaluation of best model
    print(f"\n🏆 Best model: {best_name} (Accuracy: {best_accuracy:.4f})")
    print("\n📈 Detailed evaluation:")
    
    preds = best_model.predict(X_test)
    print(f"Accuracy: {best_accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, preds, target_names=["ham", "spam"]))
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, preds))

    # 6) Save best model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\n✅ Best model ({best_name}) saved to {MODEL_PATH}")
    
    # 7) Test with sample messages
    print("\n🧪 Testing with sample messages:")
    test_messages = [
        "Congratulations! You've won $1000! Click here to claim now!",
        "Hi, how are you doing today?",
        "URGENT: Your account will be suspended. Call now!",
        "Let's meet for coffee tomorrow at 3pm"
    ]
    
    for msg in test_messages:
        pred = best_model.predict([msg])[0]
        prob = best_model.predict_proba([msg])[0]
        label = "SPAM" if pred == 1 else "HAM"
        confidence = prob[pred]
        print(f"   '{msg[:50]}...' → {label} ({confidence:.2%})")

if __name__ == "__main__":
    main()