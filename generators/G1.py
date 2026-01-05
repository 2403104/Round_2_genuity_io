
import os, json, pickle, pandas as pd
class _G1:
    def __init__(self):
        path = os.path.join(os.path.dirname(__file__), "G1_model.pkl")
        if not os.path.exists(path):
            path = os.path.join(os.getcwd(), "models", "t1_model.pkl")
        with open(path, "rb") as f:
            obj = pickle.load(f)
        self.model = obj["model"]
        # preprocessor is saved but wrapper will NOT call any inverse logic
        self.preprocessor = obj.get("preprocessor")
        self.processed_columns = obj.get("columns", None)
        # metadata -> which original table columns this generator covers
        meta_path = os.path.join(os.path.dirname(__file__), "..", "metadata", "tables_info.json")
        if not os.path.exists(meta_path):
            meta_path = os.path.join(os.getcwd(), "metadata", "tables_info.json")
        with open(meta_path, "r") as jf:
            tables_info = json.load(jf)
        self.table_columns = tables_info.get("G1", [])
    def generate(self, n: int) -> pd.DataFrame:
        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")
        raw = self.model.generate(n)
        if isinstance(raw, pd.DataFrame):
            df_raw = raw.copy()
        else:
            cols = self.processed_columns or [f"f{i}" for i in range(getattr(raw, "shape", (0,))[1])]
            df_raw = pd.DataFrame(raw, columns=cols)
        if self.processed_columns is not None and df_raw.shape[1] != len(self.processed_columns):
            raise RuntimeError("Generated width mismatch vs expected processed columns")
        # Return processed-space DataFrame directly (participants will evaluate on processed space)
        return df_raw.reset_index(drop=True)
G1 = _G1()