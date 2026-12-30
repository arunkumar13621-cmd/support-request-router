"""Loading, cleaning and splitting. The Java service repeats clean() and pieces() exactly."""
import hashlib, json, re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA, MODEL = ROOT / "data", ROOT / "model"

TEAMS = {   # my own grouping of the 77 topics into six support teams
    "Cards": "activate_my_card apple_pay_or_google_pay card_about_to_expire card_acceptance card_arrival card_delivery_estimate card_linking card_not_working change_pin compromised_card contactless_not_working disposable_card_limits get_disposable_virtual_card get_physical_card getting_spare_card getting_virtual_card lost_or_stolen_card order_physical_card pin_blocked supported_cards_and_currencies virtual_card_not_working visa_or_mastercard",
    "Card payments": "Refund_not_showing_up card_payment_fee_charged card_payment_not_recognised card_payment_wrong_exchange_rate declined_card_payment direct_debit_payment_not_recognised extra_charge_on_statement pending_card_payment request_refund reverted_card_payment? transaction_charged_twice",
    "Cash": "atm_support card_swallowed cash_withdrawal_charge cash_withdrawal_not_recognised declined_cash_withdrawal pending_cash_withdrawal wrong_amount_of_cash_received wrong_exchange_rate_for_cash_withdrawal",
    "Transfers": "balance_not_updated_after_bank_transfer beneficiary_not_allowed cancel_transfer declined_transfer failed_transfer pending_transfer receiving_money transfer_fee_charged transfer_into_account transfer_not_received_by_recipient transfer_timing",
    "Top-ups and exchange": "automatic_top_up balance_not_updated_after_cheque_or_cash_deposit exchange_charge exchange_rate exchange_via_app fiat_currency_support pending_top_up top_up_by_bank_transfer_charge top_up_by_card_charge top_up_by_cash_or_cheque top_up_failed top_up_limits top_up_reverted topping_up_by_card verify_top_up",
    "Account and identity": "age_limit country_support edit_personal_details lost_or_stolen_phone passcode_forgotten terminate_account unable_to_verify_identity verify_my_identity verify_source_of_funds why_verify_identity",
}
TEAM = {topic: team for team, topics in TEAMS.items() for topic in topics.split()}


def clean(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def words(text: str) -> list[str]:
    return clean(text).split()


def pieces(text: str, low: int = 2, high: int = 5) -> list[str]:
    """Runs of 2 to 5 characters inside each word, with a space marking the word's edges. Handles typos well."""
    out = []
    for word in words(text):
        w = f" {word} "
        for n in range(low, high + 1):
            out += [w[i:i + n] for i in range(len(w) - n + 1)] if len(w) > n else [w]
            if len(w) <= n:
                break
    return out


def load_banking():
    train, test = (pd.read_csv(DATA / f"banking_{n}.csv") for n in ("train", "test"))
    for d in (train, test):
        if d.isna().any().any() or set(d["category"]) != set(TEAM):
            raise ValueError("missing values or unexpected topics")
        d["key"] = d["text"].map(clean)
    return train, test


def splits():
    """Drops repeats, and any training message that is also in the test file."""
    train, test = load_banking()
    checks = {"train_rows": len(train), "test_rows": len(test), "repeats_removed": int(train["key"].duplicated().sum()),
              "also_in_test_removed": int(train.drop_duplicates("key")["key"].isin(test["key"]).sum())}
    train = train.drop_duplicates("key")
    train = train[~train["key"].isin(test["key"])]
    fit, valid = train_test_split(train, test_size=0.15, random_state=0, stratify=train["category"])
    checks |= {"fit": len(fit), "valid": len(valid), "test": len(test)}
    return fit.reset_index(drop=True), valid.reset_index(drop=True), test, checks


def off_topic():
    """CLINC150 questions that match none of its topics, such as sports: 200 to set the cut-off, 1,000 to test it."""
    d = json.loads((DATA / "clinc_data_full.json").read_text())
    return [t for t, _ in d["oos_train"] + d["oos_val"]], [t for t, _ in d["oos_test"]]
