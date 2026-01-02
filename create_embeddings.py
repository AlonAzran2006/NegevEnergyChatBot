"""
סקריפט ליצירת embeddings - נקודת כניסה מהשורש
"""
from embeddings.create import main
import sys

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="יצירת embeddings למסמכים")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="מאפס את המאגר הקיים לפני יצירת embeddings חדשים"
    )
    args = parser.parse_args()
    
    try:
        main(reset_store=args.reset)
    except KeyboardInterrupt:
        print("\n\n⚠️ בוטל על ידי המשתמש")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ שגיאה: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
