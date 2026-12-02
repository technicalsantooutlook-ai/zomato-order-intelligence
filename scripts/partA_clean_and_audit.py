from src.cleaning import assert_clean_orders, clean_orders, load_raw_orders
raw_df = load_raw_orders("data/orders.csv")
clean_df = clean_orders(raw_df)
assert_clean_orders(clean_df)
print(f"Cleaned row count: {len(clean_df)}")