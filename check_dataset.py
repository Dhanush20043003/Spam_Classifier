# check_dataset.py
import pandas as pd
from pathlib import Path
import csv

def diagnose_csv(file_path):
    """Diagnose issues with the CSV file"""
    print(f"🔍 Diagnosing: {file_path}")
    
    if not file_path.exists():
        print("❌ File doesn't exist!")
        return False
    
    # Check file size
    file_size = file_path.stat().st_size
    print(f"📁 File size: {file_size:,} bytes")
    
    # Read first few lines to see structure
    print("\n📋 First 5 lines of the file:")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i < 5:
                    print(f"Line {i+1}: {repr(line[:100])}")  # Show first 100 chars
                else:
                    break
    except UnicodeDecodeError:
        print("   Trying with latin-1 encoding...")
        with open(file_path, 'r', encoding='latin-1') as f:
            for i, line in enumerate(f):
                if i < 5:
                    print(f"Line {i+1}: {repr(line[:100])}")
                else:
                    break
    
    # Try to read with pandas - different methods
    methods = [
        ("Standard", lambda: pd.read_csv(file_path)),
        ("Latin-1", lambda: pd.read_csv(file_path, encoding='latin-1')),
        ("Skip bad lines", lambda: pd.read_csv(file_path, encoding='latin-1', on_bad_lines='skip')),
        ("First 2 columns only", lambda: pd.read_csv(file_path, encoding='latin-1', usecols=[0,1])),
    ]
    
    successful_method = None
    df = None
    
    for method_name, method_func in methods:
        try:
            print(f"\n🧪 Trying: {method_name}")
            df = method_func()
            print(f"   ✅ Success! Shape: {df.shape}")
            print(f"   📊 Columns: {df.columns.tolist()}")
            if len(df) > 0:
                print(f"   📝 First row: {df.iloc[0].to_dict()}")
                successful_method = method_name
                break
        except Exception as e:
            print(f"   ❌ Failed: {str(e)[:100]}")
    
    return df, successful_method

def fix_dataset(df, output_path):
    """Fix the dataset and save clean version"""
    print(f"\n🔧 Fixing dataset...")
    
    # Show original columns
    print(f"Original columns: {df.columns.tolist()}")
    
    # Common SMS spam dataset formats
    if 'v1' in df.columns and 'v2' in df.columns:
        # Standard format: v1 = label, v2 = message
        clean_df = df[['v1', 'v2']].copy()
        clean_df = clean_df.rename(columns={'v1': 'label', 'v2': 'message'})
    elif 'label' in df.columns and 'message' in df.columns:
        clean_df = df[['label', 'message']].copy()
    elif 'label' in df.columns and 'text' in df.columns:
        clean_df = df[['label', 'text']].copy()
        clean_df = clean_df.rename(columns={'text': 'message'})
    elif len(df.columns) >= 2:
        # Take first two columns
        clean_df = df.iloc[:, :2].copy()
        clean_df.columns = ['label', 'message']
    else:
        print("❌ Cannot determine column structure")
        return None
    
    # Clean labels
    print(f"Original labels: {clean_df['label'].value_counts().to_dict()}")
    
    # Standardize labels
    clean_df['label'] = clean_df['label'].astype(str).str.lower().str.strip()
    
    # Map various spam/ham variations
    label_mapping = {
        'ham': 'ham',
        'spam': 'spam',
        '0': 'ham',
        '1': 'spam',
        'legitimate': 'ham',
        'not spam': 'ham'
    }
    
    # Apply mapping
    clean_df['label'] = clean_df['label'].map(label_mapping)
    
    # Remove rows with unmapped labels
    before_count = len(clean_df)
    clean_df = clean_df.dropna(subset=['label'])
    after_count = len(clean_df)
    
    if before_count != after_count:
        print(f"   Removed {before_count - after_count} rows with invalid labels")
    
    # Remove empty messages
    clean_df = clean_df.dropna(subset=['message'])
    clean_df = clean_df[clean_df['message'].str.strip() != '']
    
    print(f"   Final shape: {clean_df.shape}")
    print(f"   Final labels: {clean_df['label'].value_counts().to_dict()}")
    
    # Save clean dataset
    clean_df.to_csv(output_path, index=False)
    print(f"   ✅ Saved clean dataset to: {output_path}")
    
    return clean_df

def main():
    original_path = Path("data/spam.csv")
    backup_path = Path("data/spam_original_backup.csv")
    clean_path = Path("data/spam_clean.csv")
    
    print("🚀 CSV Dataset Diagnostic Tool")
    print("=" * 50)
    
    # Diagnose original file
    result = diagnose_csv(original_path)
    
    if result == False:
        print("❌ Cannot proceed - file not found")
        return
    
    df, method = result
    
    if df is None:
        print("❌ Cannot read the CSV file with any method")
        print("🔧 The file might be corrupted. Try downloading it again.")
        return
    
    # Create backup
    print(f"\n💾 Creating backup: {backup_path}")
    import shutil
    shutil.copy2(original_path, backup_path)
    
    # Fix dataset
    clean_df = fix_dataset(df, clean_path)
    
    if clean_df is not None:
        # Show sample data
        print(f"\n📊 Sample of clean data:")
        print(clean_df.head(10))
        
        # Replace original with clean version
        print(f"\n🔄 Replacing original file with clean version...")
        shutil.copy2(clean_path, original_path)
        
        print(f"\n✅ Dataset fixed successfully!")
        print(f"   - Original backed up to: {backup_path}")
        print(f"   - Clean version saved as: {original_path}")
        print(f"   - Total messages: {len(clean_df)}")
        print(f"   - Ham: {len(clean_df[clean_df['label']=='ham'])}")
        print(f"   - Spam: {len(clean_df[clean_df['label']=='spam'])}")
        
        print(f"\n🎯 Now you can run: python train_spam.py")
    else:
        print("❌ Failed to fix dataset")

if __name__ == "__main__":
    main()