"""
Script 12: Control list for the estimations

Classifies every column of the event panel by role, source and timing and
decides whether it may enter the nuisance functions. Writes
scripts/kontrollliste_v2.csv, which notebooks 14_dml, 15_dml_noEARET, 16_causal_forest and
17_causal_forest_regimes read instead of hard-coded exclusion lists. The file is also the basis
of Appendix A.

Rule: a control must be known before the announcement and must not be part
of the earnings surprise itself.

Decisions
  bleibt              known before the announcement, used as is
  bleibt (verzögert)  built from the announced quarter; script 13 sets it to
                      the value of the firm's preceding fiscal quarter
  raus                part of the treatment, reported with the announcement,
                      or a duplicate of another column
  entfällt            constant or empty in the panel

Use in the notebooks
  W_common   = role "Kontrolle" with decision "bleibt" or "bleibt (verzögert)"
  Surprise treatments (14, 15) and the forests (16, 17, 35, 36):
               W_common + role "H&S-Variable" + role "Merkmal V"
               (in the forests V enters as X and therefore also the nuisance)
  Other treatments in 14 (Table 5.1): W_common, as before

Input : data/processed/panel_final_neu.parquet and the intermediate files of
        scripts 01, 04 and 05 (for the source of each column)
Output: scripts/kontrollliste_v2.csv (semicolon-separated, UTF-8)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT      = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RAW       = ROOT / "data" / "raw"
PANEL     = PROCESSED / "panel_final_neu.parquet"
OUT       = Path(__file__).resolve().parent / "kontrollliste_v2.csv"

IDENT    = ["permno", "gvkey", "rdq", "datadate", "datafqtr", "fyearq", "fqtr", "eom"]
OUTCOME  = ["CAR_2_10", "CAR_2_30", "CAR_2_61", "CAR_2_90"]
SURPRISE = ["SUE", "SUE_SD", "SUE_decile", "SUE_BT", "SUE_BT_decile", "EAR", "EAR_decile"]
V        = ["SIZE", "BETA", "BM", "ILLIQ", "ARBRISK", "DOLVOL", "VOL", "TURNOVER"]
# Treatments of Table 5.1 that are not surprise measures and not in V
HS_TREAT = ["PASTRET", "REPLAG", "SAMEFIS", "RUNUP", "LEV", "LOSS", "NRANK", "PRICE"]

TREAT_COMPONENT = {
    "surprise":     "Zähler von SUE und SUE_BT (EPS-Veränderung des gemeldeten Quartals)",
    "surprise_std": "Streuung der Surprises einschließlich des aktuellen Quartals",
}
ANNOUNCED_RAW = ["epsfxq", "epspxq", "epsfxq_f", "atq", "dlttq", "dlcq", "ceqq",
                 "seqq", "pstkq", "ibq", "saleq", "revtq", "niq", "cogsq", "xsgaq",
                 "capsq", "dpq", "txpq", "cheq", "actq", "lctq", "invtq", "xrdq",
                 "rectq", "cshoq", "book_eq"]
DUPLICATES = {
    "mkt_eq":       ("SIZE", "Marktwert am Quartalsende, Spearman 0,995 mit SIZE"),
    "me_company":   ("SIZE", "Marktwert auf Unternehmensebene, Spearman 0,998 mit SIZE"),
    "BETASQ":       ("BETA", "exakt BETA² (Skript 07)"),
    "BM_comp":      ("BM", "Compustat-BM des gemeldeten Quartals, Spearman 0,944 mit BM"),
    "ivol_ff3_21d": ("IDIOVOL", "identisch mit IDIOVOL (Skript 07)"),
    "PS":           ("MS", "in 98,8 % der Fälle gleich MS"),
    "prccq_f":      ("prccq", "Kopie von prccq"),
    "fyear_lag1":   ("year", "Jahreszahl, redundant zu year"),
    "n_announcers": ("NRANK", "Rohzahl, NRANK ist ihr Dezil"),
    "sic":          ("ff49", "Branchencode, redundant zu ff49"),
    "ff48":         ("ff49", "Branchencode, redundant zu ff49"),
}
CONSTANT = ["common", "obs_main", "primary_sec", "exch_main", "excntry"]
EMPTY    = ["INDMOM", "PRICEDELAY"]
# Compustat-based characteristics computed from the announced quarter
# (script 04, recomputed in 07 and 08) plus the announcement-day volume
LAGGED = ["CASHDEBT", "CASHPR", "DEPR", "DIVI", "DIVO", "HERF", "ORGCAP", "PCHDEPR",
          "PCHSALEINV", "RD", "REALESTATE", "ROAVOL", "ROIC", "SALECASH", "SALEINV",
          "SALEREC", "CONVIND", "SECURED", "SECUREDIND", "STDACC", "PCHCURRAT",
          "PCHQUICK", "BM_IA", "MVE_IA", "CHATOIA", "CHEMPIA", "CHPMIA", "CFP_IA",
          "PCHCAPX_IA", "ABSACC", "ACC", "PCTACC", "GRCAPX", "AEAVOL", "LEV"]
LAG_REASON = {
    "AEAVOL": "Volumen am Ankündigungstag (t-1 bis t), Reaktion auf die Meldung; "
              "verzögert auf die vorherige Ankündigung wie bei Green et al. (2017)",
    "LEV":    "Bilanz des gemeldeten Quartals",
}

DESC = {
    "permno": "CRSP permanent security identifier", "gvkey": "Compustat company identifier",
    "rdq": "Earnings announcement date", "datadate": "Fiscal quarter end",
    "datafqtr": "Fiscal year and quarter", "fyearq": "Fiscal year", "fqtr": "Fiscal quarter",
    "eom": "Month end of the matched Global Factor Data record",
    "CAR_2_10": "Cumulative abnormal return, days +2 to +10",
    "CAR_2_30": "Cumulative abnormal return, days +2 to +30",
    "CAR_2_61": "Cumulative abnormal return, days +2 to +61",
    "CAR_2_90": "Cumulative abnormal return, days +2 to +90",
    "SUE": "Price-scaled unexpected earnings", "SUE_SD": "Volatility-scaled unexpected earnings",
    "SUE_decile": "Within-quarter decile of SUE",
    "SUE_BT": "Bernard-Thomas standardized unexpected earnings",
    "SUE_BT_decile": "Within-quarter decile of SUE_BT",
    "EAR": "Earnings announcement return (Brandt et al., 2008)",
    "EAR_decile": "Within-quarter decile of EAR",
    "SIZE": "Log market equity", "BETA": "Market beta, weekly returns, three years",
    "BM": "Book-to-market equity", "ILLIQ": "Amihud illiquidity, 126 days",
    "ARBRISK": "Residual variance of the market model, 200 days to t-30",
    "DOLVOL": "Dollar trading volume, 126-day average", "VOL": "Trading volume",
    "TURNOVER": "Share turnover, 126-day average",
    "PASTRET": "Raw return from t-230 to t-30", "REPLAG": "Reporting lag in days",
    "SAMEFIS": "Announcement in the same fiscal year as the preceding one",
    "RUNUP": "Abnormal return from t-30 to t-1",
    "LEV": "Long-term debt plus debt in current liabilities over total assets",
    "LOSS": "Loss in the preceding quarter",
    "NRANK": "Decile of the number of firms announcing on the same day",
    "PRICE": "Share price, ranked", "EARET": "Abnormal return on days t-1 to t",
    "EXPRISK": "Explained variance of the market model, 200 days to t-30",
    "DECR": "Earnings decrease from t-2 to t-1",
    "epsfxq": "Diluted EPS excl. extraordinary items", "epspxq": "Basic EPS excl. extraordinary items",
    "epsfxq_f": "Copy of epsfxq", "prccq": "Share price at fiscal quarter end",
    "prccq_f": "Copy of prccq", "cshoq": "Common shares outstanding",
    "atq": "Total assets", "dlttq": "Long-term debt", "dlcq": "Debt in current liabilities",
    "ceqq": "Common equity", "seqq": "Stockholders' equity", "pstkq": "Preferred stock",
    "ibq": "Income before extraordinary items", "saleq": "Sales", "revtq": "Revenue",
    "niq": "Net income", "cogsq": "Cost of goods sold", "xsgaq": "SG&A expense",
    "capsq": "Capital surplus", "dpq": "Depreciation and amortization",
    "txpq": "Income taxes payable", "cheq": "Cash and short-term investments",
    "actq": "Current assets", "lctq": "Current liabilities", "invtq": "Inventories",
    "xrdq": "R&D expense", "rectq": "Receivables",
    "eps_lag1": "EPS of the preceding quarter", "eps_lag2": "EPS two quarters earlier",
    "eps_lag4": "EPS four quarterly records earlier",
    "surprise": "EPS change against the same quarter of the previous year",
    "price_lag1": "Share price at the end of the preceding quarter",
    "surprise_std": "Standard deviation of the last eight surprises incl. the current one",
    "ibq_lag1": "Income before extraordinary items, preceding quarter",
    "fyear_lag1": "Fiscal year of the preceding record",
    "n_announcers": "Number of firms announcing on the same day",
    "book_eq": "Book equity", "mkt_eq": "Market equity at fiscal quarter end",
    "BM_comp": "Book-to-market from Compustat",
    "est_n": "Number of returns in the market-model estimation window",
    "AEAVOL": "Abnormal dollar volume on days t-1 to t",
    "assets": "Total assets", "at_me": "Assets to market equity",
    "beta_21d": "Market beta, 21 days", "book_equity": "Book equity",
    "cash_me": "Cash to market equity", "debt_me": "Debt to market equity",
    "me_company": "Market equity, company level", "net_income": "Net income",
    "niq_at_chg1": "Change in quarterly return on assets",
    "niq_be_chg1": "Change in quarterly return on equity",
    "ret_6_1": "Return from month t-6 to t-1", "rvol_252d": "Return volatility, 252 days",
    "sales": "Sales", "sic": "SIC industry code", "ff49": "Fama-French 49 industry",
    "ff48": "Fama-French 48 industry", "zero_trades_126d": "Zero-trading days, 126 days",
    "zero_trades_252d": "Zero-trading days, 252 days",
    "ivol_ff3_21d": "Idiosyncratic volatility, three-factor model, 21 days",
    "common": "GFD filter flag", "obs_main": "GFD filter flag",
    "primary_sec": "GFD filter flag", "exch_main": "GFD filter flag", "excntry": "GFD filter flag",
    "year": "Calendar year of the announcement",
    "INDMOM": "Industry momentum", "PRICEDELAY": "Price delay",
    "ABSACC": "Absolute accruals", "ACC": "Working capital accruals",
    "AGE": "Years since first Compustat coverage", "AGR": "Asset growth",
    "BASPREAD": "Bid-ask spread", "BETASQ": "Beta squared",
    "BM_IA": "Industry-adjusted book-to-market", "CASH": "Cash holdings",
    "CASHDEBT": "Cash flow to debt", "CASHPR": "Cash productivity", "CFP": "Cash flow to price",
    "CFP_IA": "Industry-adjusted cash flow to price",
    "CHATOIA": "Industry-adjusted change in asset turnover",
    "CHCSHO": "Change in shares outstanding",
    "CHEMPIA": "Industry-adjusted change in employees", "CHINV": "Change in inventory",
    "CHMOM": "Change in six-month momentum",
    "CHPMIA": "Industry-adjusted change in profit margin", "CHTX": "Change in tax expense",
    "CINVEST": "Corporate investment", "CONVIND": "Convertible debt indicator",
    "CURRAT": "Current ratio", "DEPR": "Depreciation over PP&E",
    "DIVI": "Dividend initiation", "DIVO": "Dividend omission", "DY": "Dividend yield",
    "EGR": "Growth in common shareholder equity", "EP": "Earnings to price",
    "GMA": "Gross profitability", "GRCAPX": "Growth in capital expenditures",
    "GRLTNOA": "Growth in long-term net operating assets",
    "HERF": "Industry sales concentration", "HIRE": "Employee growth",
    "IDIOVOL": "Idiosyncratic return volatility", "INVEST": "Capital expenditures and inventory",
    "LGR": "Growth in liabilities", "MAXRET": "Maximum daily return",
    "MOM12M": "Twelve-month momentum", "MOM1M": "One-month momentum",
    "MOM36M": "36-month momentum", "MS": "Financial statement score",
    "MVE_IA": "Industry-adjusted size", "NINCR": "Number of earnings increases",
    "OPERPROF": "Operating profitability", "ORGCAP": "Organizational capital",
    "PCHCAPX_IA": "Industry-adjusted change in capital expenditures",
    "PCHCURRAT": "Change in current ratio", "PCHDEPR": "Change in depreciation",
    "PCHGM_PCHSALE": "Change in gross margin minus change in sales",
    "PCHQUICK": "Change in quick ratio",
    "PCHSALE_PPCHINVT": "Change in sales minus change in inventory",
    "PCHSALE_PCHRECT": "Change in sales minus change in receivables",
    "PCHSALE_PCHXSGA": "Change in sales minus change in SG&A",
    "PCHSALEINV": "Change in sales to inventory", "PCTACC": "Percent accruals",
    "PS": "Financial statement score (copy)", "QUICK": "Quick ratio", "RD": "R&D indicator",
    "RD_MVE": "R&D to market capitalization", "RD_SALE": "R&D to sales",
    "REALESTATE": "Real estate holdings", "RETVOL": "Return volatility",
    "ROAQ": "Return on assets", "ROAVOL": "Earnings volatility", "ROEQ": "Return on equity",
    "ROIC": "Return on invested capital", "RSUP": "Revenue surprise",
    "SALECASH": "Sales to cash", "SALEINV": "Sales to inventory",
    "SALEREC": "Sales to receivables", "SECURED": "Secured debt",
    "SECUREDIND": "Secured debt indicator", "SGR": "Sales growth", "SIN": "Sin stocks",
    "SP": "Sales to price", "STD_DOLVOL": "Volatility of dollar trading volume",
    "STD_TURN": "Volatility of share turnover", "STDACC": "Accrual volatility",
    "STDCF": "Cash flow volatility", "TANG": "Debt capacity over firm tangibility",
    "TB": "Tax income to book income", "ZEROTRADE": "Zero-trading days, 21 days",
}


def sources():
    gfd   = set(pq.read_schema(RAW / "contrib_gf.parquet").names)
    comp  = set(pq.read_schema(PROCESSED / "events_compustat.parquet").names)
    crsp  = set(pq.read_schema(PROCESSED / "events_crsp.parquet").names)
    green = set(pq.read_schema(PROCESSED / "green_remaining.parquet").names)
    return gfd, comp, crsp, green


def source_and_timing(col, gfd, comp, crsp, green):
    if col in ("ABSACC", "ACC", "PCTACC", "GRCAPX", "DEPR", "RD", "CASHPR"):
        return "Compustat (Skript 07)", "gemeldetes Quartal"
    if col in ("STDACC", "BM_IA", "DIVI", "DIVO"):
        return "Compustat (Skript 08)", "gemeldetes Quartal"
    if col == "BETA":
        return "CRSP (Skript 06)", "vor der Ankündigung"
    if col == "BETASQ":
        return "CRSP (Skript 07)", "vor der Ankündigung"
    if col == "IDIOVOL":
        return "Global Factor Data (Skript 07)", "Monatsende vor der Ankündigung"
    if col == "AEAVOL":
        return "CRSP (Skript 05)", "Ankündigungstag"
    if col == "SUE_decile":
        return "Compustat (Skript 05)", "gemeldetes Quartal"
    if col in ("SUE_BT", "SUE_BT_decile"):
        return "Compustat (Skript 10)", "gemeldetes Quartal"
    if col in ("EAR", "EAR_decile"):
        return "CRSP (Skript 11)", "Ankündigungstag"
    if col in crsp:
        timing = {"EARET": "Ankündigungstag"}.get(col, "vor der Ankündigung")
        if col.startswith("CAR_"):
            timing = "nach der Ankündigung"
        return "CRSP (Skript 04)", timing
    if col in comp:
        pre = {"eps_lag1", "eps_lag2", "eps_lag4", "price_lag1", "ibq_lag1", "fyear_lag1",
               "LOSS", "DECR", "prccq", "prccq_f", "mkt_eq"}
        day = {"REPLAG", "SAMEFIS", "NRANK", "n_announcers", "rdq"}
        if col in pre:
            return "Compustat (Skript 04)", "vor der Ankündigung"
        if col in day:
            return "Compustat (Skript 04)", "Ankündigungstag"
        return "Compustat (Skript 04)", "gemeldetes Quartal"
    if col in gfd:
        return "Global Factor Data (Skript 01)", "Monatsende vor der Ankündigung"
    if col in green:
        if col in ("year", "ff48", "SIN", "sic"):
            return "Compustat (Skript 04)", "statisch"
        return "Compustat (Skript 04)", "gemeldetes Quartal"
    return "unbekannt", "unbekannt"


def classify(col):
    if col in IDENT:
        return "Identifikator", "nie Kontrolle", "", ""
    if col in OUTCOME:
        return "Outcome", "nie Kontrolle", "", ""
    if col in SURPRISE:
        return "Surprise-Maß (Treatment)", "nie Kontrolle", "", ""
    if col in V:
        return "Merkmal V", "nur Surprise-Zeilen und Forests", \
               "im Forest als X und damit in beiden Nuisance-Modellen", ""
    if col in HS_TREAT:
        dec = "nur Surprise-Zeilen und Forests"
        reason = "Treatment in Tab. 5.1; beim SUE-Effekt Kontrolle wie bei H&S"
        if col == "LEV":
            reason += "; " + LAG_REASON["LEV"] + ", wird verzögert"
        return "H&S-Variable", dec, reason, ""
    if col in TREAT_COMPONENT:
        return "Kontrolle", "raus", "Bestandteil des Treatments: " + TREAT_COMPONENT[col], ""
    if col in ANNOUNCED_RAW:
        return "Kontrolle", "raus", "Wert des gemeldeten Quartals, wird mit der Ankündigung veröffentlicht", ""
    if col in DUPLICATES:
        dup, why = DUPLICATES[col]
        return "Kontrolle", "raus", "Duplikat: " + why, dup
    if col in CONSTANT:
        return "Kontrolle", "entfällt", "im Panel konstant", ""
    if col in EMPTY:
        return "Kontrolle", "entfällt", "im Panel leer", ""
    if col in LAGGED:
        why = LAG_REASON.get(col, "aus dem gemeldeten Quartal berechnet")
        return "Kontrolle", "bleibt (verzögert)", why + "; Skript 13 setzt den Wert des Vorquartals ein", ""
    if col == "EARET":
        return "Kontrolle", "bleibt", "Reaktion am Ankündigungstag; bleibt wie bei H&S", ""
    return "Kontrolle", "bleibt", "vor der Ankündigung bekannt", ""


def main():
    gfd, comp, crsp, green = sources()
    pf = pq.ParquetFile(PANEL)
    cols = pf.schema_arrow.names
    sue = pf.read(columns=["SUE_BT"]).column(0).to_pandas()
    rows = []
    for col in cols:
        role, decision, reason, dup = classify(col)
        src, timing = source_and_timing(col, gfd, comp, crsp, green)
        s = pf.read(columns=[col]).column(0).to_pandas()
        miss = float(s.isna().mean())
        rho = np.nan
        if pd.api.types.is_numeric_dtype(s) and col != "SUE_BT" and s.nunique(dropna=True) > 1:
            rho = s.corr(sue, method="spearman")
        rows.append({"variable": col, "rolle": role, "entscheidung": decision,
                     "grund": reason, "duplikat_von": dup, "quelle": src,
                     "zeitpunkt": timing, "anteil_fehlend": round(miss, 3),
                     "spearman_mit_SUE_BT": None if pd.isna(rho) else round(float(rho), 3),
                     "beschreibung_en": DESC.get(col, "")})
    out = pd.DataFrame(rows)
    order = {"Kontrolle": 0, "H&S-Variable": 1, "Merkmal V": 2,
             "Surprise-Maß (Treatment)": 3, "Outcome": 4, "Identifikator": 5}
    dec_order = {"raus": 0, "bleibt (verzögert)": 1, "bleibt": 2, "entfällt": 3}
    out = out.sort_values(by=["rolle", "entscheidung", "variable"],
                          key=lambda c: c.map(order) if c.name == "rolle"
                          else c.map(dec_order).fillna(9) if c.name == "entscheidung" else c)
    out.to_csv(OUT, sep=";", index=False, encoding="utf-8-sig", decimal=",")

    unknown = out.loc[out.quelle == "unbekannt", "variable"].tolist()
    nodesc = out.loc[out.beschreibung_en == "", "variable"].tolist()
    print(f"{len(out)} Spalten klassifiziert -> {OUT.name}")
    print(out.groupby(["rolle", "entscheidung"]).size().to_string())
    print("Ohne Quelle:", unknown or "keine")
    print("Ohne Beschreibung:", nodesc or "keine")
    w = out[(out.rolle == "Kontrolle") & out.entscheidung.str.startswith("bleibt")]
    print(f"W_common: {len(w)} Spalten")
    top = out[out.rolle == "Kontrolle"].dropna(subset=["spearman_mit_SUE_BT"])
    top = top.reindex(top.spearman_mit_SUE_BT.abs().sort_values(ascending=False).index).head(12)
    print(top[["variable", "entscheidung", "spearman_mit_SUE_BT"]].to_string(index=False))


if __name__ == "__main__":
    main()
