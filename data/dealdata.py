import os
import pandas as pd

def main():
    """
    To change the data from txt to csv
    """
    time_path = os.path.join("SH#880823fen1.txt")
    day_path = os.path.join("SH#880823.txt")

    df = pd.read_csv(time_path, sep=r"\s+", engine="python")
    print(df)
    df.to_csv("SH#880823fen.csv", index=False, encoding="utf-8-sig")

    df = pd.read_csv(day_path, sep=r"\s+", engine="python")
    print(df)
    df.to_csv("SH#880823.csv", index=False, encoding="utf-8-sig")

def load_data(path):
    """
    To load the data from a csv file
    """
    # Make sure the columns
    df = pd.read_csv(path)
    print(df.columns)
    df.columns = [c.strip().lower() for c in df.columns]
    print(df.columns)

    # Clear the data
    # First make sure the data sort by time from low to high
    df["date"] = pd.to_datetime(df["date"])
    clean_before_len_ = len(df)
    df = df.dropna()
    clean_after_len_ = len(df)
    print(f"Thers are {clean_after_len_ - clean_before_len_} lines data with empty cell! All has been remove!")
    df = df.sort_values("date").reset_index(drop = True)

    # Second we need to make other line become number
    for column in df.columns:
        if column == "date":
            continue
        df[column] = pd.to_numeric(df[column], errors="coerce")

    print(df)
    return df

if __name__ == "__main__":
    main()