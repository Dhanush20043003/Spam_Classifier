# create_proper_dataset.py
import pandas as pd
from pathlib import Path

def create_comprehensive_spam_dataset():
    """Create a comprehensive spam dataset with proper format"""
    
    # Large dataset with realistic examples
    data = [
        # HAM messages (legitimate messages)
        ['ham', "Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat..."],
        ['ham', "Ok lar... Joking wif u oni..."],
        ['ham', "U dun say so early hor... U c already then say..."],
        ['ham', "Nah I don't think he goes to usf, he lives around here though"],
        ['ham', "Even my brother is not like to speak with me. They treat me like aids patent."],
        ['ham', "I'm gonna be home soon and i don't want to talk about this stuff anymore tonight, k? I've cried enough today."],
        ['ham', "I've been searching for the right words to thank you for this breather. I promise i wont take your help for granted and will fulfil my promise. You have been wonderful and a blessing at all times"],
        ['ham', "I HAVE A DATE ON SUNDAY WITH WILL!!"],
        ['ham', "Oh k...i'm watching here:)"],
        ['ham', "Eh u remember how 2 spell his name... Yes i did. He v naughty make until i v wet."],
        ['ham', "Fine if thats the way u feel. Thats the way its gota b"],
        ['ham', "Is that seriously how you spell his name?"],
        ['ham', "I'm going to try for 2 months ha ha only joking"],
        ['ham', "So ü pay first lar... Then when is da stock comin..."],
        ['ham', "Aft i finish my lunch then i go str down lor. Ard 3 smth lor. U finish ur lunch already?"],
        ['ham', "Waiting for your call."],
        ['ham', "Hi babe, can you give me a call? I need to tell you something important."],
        ['ham', "Sorry, I'll call you later. I'm in a meeting."],
        ['ham', "What time do you want to meet up today?"],
        ['ham', "Thanks for the birthday gift! I love it!"],
        ['ham', "Can you send me that document you mentioned?"],
        ['ham', "The weather is beautiful today, isn't it?"],
        ['ham', "I'm running a bit late. See you in 10 minutes."],
        ['ham', "How was your day at work?"],
        ['ham', "Let's grab lunch tomorrow at that new place."],
        ['ham', "Good morning! Hope you have a great day!"],
        ['ham', "Thanks for helping me move yesterday."],
        ['ham', "The movie was amazing! We should go again sometime."],
        ['ham', "I'll pick you up at 7 pm for dinner."],
        ['ham', "Don't forget about the meeting at 3 pm."],
        ['ham', "Hope you feel better soon. Take care!"],
        ['ham', "Just finished my workout. Feeling great!"],
        ['ham', "Can you help me with this project?"],
        ['ham', "The presentation went really well today."],
        ['ham', "I'm so excited about the vacation next week!"],
        ['ham', "Thanks for the recommendation. I'll check it out."],
        ['ham', "Happy anniversary! Love you!"],
        ['ham', "The package should arrive tomorrow."],
        ['ham', "Great job on the exam! Congratulations!"],
        ['ham', "I'm at the grocery store. Do you need anything?"],
        
        # SPAM messages (promotional/suspicious messages)
        ['spam', "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's"],
        ['spam', "FreeMsg Hey there darling it's been 3 week's now and no word back! I'd like some fun you up for it still? Tb ok! XxX std chgs to send, £1.50 to rcv"],
        ['spam', "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only."],
        ['spam', "Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with camera for Free! Call The Mobile Update Co FREE on 08002986030"],
        ['spam', "SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575. Cost 150p/day, 6days, 16+ TsandCs apply Reply HL 4 info"],
        ['spam', "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010 T&C www.dbuk.net LCCLTD POBOX 4403LDNW1A7RW18"],
        ['spam', "XXXMobileMovieClub: To use your credit, click the WAP link in the next txt message or click here>> http://wap. XXX .mobi/bs. FREE Sex!"],
        ['spam', "England v Macedonia - dont miss the goals/team news. Txt ur national team to 87077 eg ENGLAND to 87077 Try:WALES, SCOTLAND 4txt/ü1.20 POBOXox36504W45WQ 16+"],
        ['spam', "SMS. ac Sptv: The New Jersey Devils and the Detroit Red Wings play Ice Hockey. Correct or Incorrect? End? Reply END SPTV"],
        ['spam', "ROMCAPspam Everyone around should be responding well to your presence since you are so warm and outgoing. You are so... Reply STOP to end"],
        ['spam', "CONGRATULATIONS! You have won $10000 in our monthly lottery! To claim your prize, call 1-800-WINNER now!"],
        ['spam', "URGENT ALERT: Your bank account has been compromised. Click here immediately to secure your account!"],
        ['spam', "You've been selected for a FREE iPhone 15! Limited time offer! Text YES to 55555 to claim now!"],
        ['spam', "Make $5000/week working from home! No experience required! Call now: 1-888-EASY-MONEY"],
        ['spam', "HOT SINGLES in your area want to meet YOU tonight! Click here for instant access!"],
        ['spam', "Your computer is INFECTED! Download our antivirus software now to protect your data!"],
        ['spam', "FINAL NOTICE: Your student loan payment is overdue. Call immediately to avoid legal action!"],
        ['spam', "You qualify for a $50,000 personal loan! Bad credit OK! Apply now at EasyLoans.com"],
        ['spam', "FREE VACATION to Hawaii! Just pay a small processing fee of $99. Book now!"],
        ['spam', "BREAKING NEWS: Local resident makes $10,000/month with this one simple trick!"],
        ['spam', "Your prescription is ready for pickup. If you didn't order any medication, ignore this message."],
        ['spam', "Congratulations! You're our 1,000th visitor today! Claim your $1000 Amazon gift card!"],
        ['spam', "WEIGHT LOSS MIRACLE! Lose 30 pounds in 30 days! Order now and get FREE shipping!"],
        ['spam', "Your Netflix subscription has expired. Click here to renew and avoid service interruption."],
        ['spam', "You've inherited $2.5 million from a distant relative! Contact our office to claim your fortune!"],
        ['spam', "URGENT: Your Apple ID has been locked due to suspicious activity. Verify your account now!"],
        ['spam', "Get rich quick with cryptocurrency! Our secret formula guarantees 1000% returns!"],
        ['spam', "FREE trial of premium dating site! Find your soulmate today! (Auto-renewal at $29.99/month)"],
        ['spam', "Your package delivery failed. Pay $3.95 redelivery fee to reschedule delivery."],
        ['spam', "IMPORTANT: Your car warranty is about to expire! Call now to extend coverage!"],
        ['spam', "You've won a brand new Tesla Model S! No purchase necessary! Click to claim!"],
        ['spam', "ADULT CONTENT WARNING: Click here to access premium adult entertainment!"],
        ['spam', "Your credit score has improved! You now qualify for exclusive credit card offers!"],
        ['spam', "FLASH SALE: 90% off designer handbags! Today only! Limited quantities available!"],
        ['spam', "Your Social Security benefits may be suspended. Call this number immediately!"],
        ['spam', "Congratulations! You've been pre-approved for a $25,000 credit line!"],
        ['spam', "URGENT TAX NOTICE: You owe $5,847 in back taxes. Pay now to avoid arrest!"],
        ['spam', "Your Amazon Prime membership expires today! Renew now to continue benefits!"],
        ['spam', "You've been randomly selected for our customer satisfaction survey. Win $100!"],
        ['spam', "DANGER: Virus detected on your phone! Install our security app immediately!"],
    ]
    
    # Create DataFrame with proper column names
    df = pd.DataFrame(data, columns=['v1', 'v2'])
    
    # Create data directory
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Save to CSV
    csv_path = data_dir / "spam.csv"
    df.to_csv(csv_path, index=False)
    
    # Print statistics
    ham_count = len(df[df['v1'] == 'ham'])
    spam_count = len(df[df['v1'] == 'spam'])
    
    print("✅ Created comprehensive spam dataset!")
    print(f"   📁 File: {csv_path}")
    print(f"   📊 Total messages: {len(df)}")
    print(f"   📧 Ham (legitimate): {ham_count}")
    print(f"   🚨 Spam: {spam_count}")
    print(f"   ⚖️  Balance: {spam_count/len(df)*100:.1f}% spam")
    
    print("\n📝 Sample messages:")
    print("HAM:", df[df['v1']=='ham']['v2'].iloc[0][:50] + "...")
    print("SPAM:", df[df['v1']=='spam']['v2'].iloc[0][:50] + "...")
    
    return csv_path

if __name__ == "__main__":
    print("🚀 Creating Proper Spam Dataset")
    print("=" * 40)
    create_comprehensive_spam_dataset()
    print("\n🎯 Now run: python train_spam.py")