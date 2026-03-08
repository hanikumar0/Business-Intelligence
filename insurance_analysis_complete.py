import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# Set style for visualizations
sns.set_theme(style="whitegrid", palette="viridis")

def generate_insurance_data():
    print("Generating Policy Sales Data...")
    num_policies = 1_000_000
    
    # 1. Customer and Vehicle IDs
    customer_ids = np.arange(1, num_policies + 1)
    vehicle_ids = np.arange(1001, num_policies + 1001)
    
    # 2. Tenures distribution: 20%, 30%, 40%, 10%
    tenure_choices = [1, 2, 3, 4]
    tenure_probs = [0.2, 0.3, 0.4, 0.1]
    tenures = np.random.choice(tenure_choices, size=num_policies, p=tenure_probs)
    
    # 3. Purchase dates evenly across 2024
    start_date_2024 = pd.Timestamp('2024-01-01')
    days_in_2024 = 366 # 2024 is a leap year
    
    # Vectorized purchase date generation
    day_indices = np.arange(num_policies) % days_in_2024
    np.random.shuffle(day_indices)
    purchase_offset = pd.to_timedelta(day_indices, unit='D')
    purchase_dates = start_date_2024 + purchase_offset
    
    # 4. Policy dates
    start_dates = purchase_dates + pd.to_timedelta(365, unit='D')
    
    # End date calculation
    end_dates = start_dates + pd.to_timedelta(tenures * 365, unit='D')
    
    # 5. Premium and Vehicle Value
    premiums = tenures * 100
    vehicle_value = 100_000
    
    df_policies = pd.DataFrame({
        'Customer_ID': customer_ids,
        'Vehicle_ID': vehicle_ids,
        'Vehicle_Value': vehicle_value,
        'Premium': premiums,
        'Policy_Purchase_Date': purchase_dates,
        'Policy_Start_Date': start_dates,
        'Policy_End_Date': end_dates,
        'Policy_Tenure': tenures
    })
    print("Policy generation complete.")
    
    # --- Claims Simulation ---
    print("Generating Claims Data...")
    
    # 2025 Claims
    eligible_days = [7, 14, 21, 28]
    mask_2025 = df_policies['Policy_Purchase_Date'].dt.day.isin(eligible_days)
    df_eligible_2025 = df_policies[mask_2025].copy()
    
    num_claims_2025 = int(len(df_eligible_2025) * 0.3)
    df_claims_2025 = df_eligible_2025.sample(n=num_claims_2025, random_state=42).copy()
    df_claims_2025['Claim_Date'] = df_claims_2025['Policy_Start_Date']
    df_claims_2025['Claim_Amount'] = 10_000
    df_claims_2025['Claim_Type'] = 1
    
    # 2026 Claims (Jan 1 to Feb 28, 2026)
    df_eligible_2026 = df_policies[df_policies['Policy_Tenure'] == 4].copy()
    num_claims_2026 = int(len(df_eligible_2026) * 0.1)
    df_claims_2026_sel = df_eligible_2026.sample(n=num_claims_2026, random_state=42).copy()
    
    # Distribute over 59 days
    claim_start_2026 = pd.Timestamp('2026-01-01')
    c_indices = np.arange(num_claims_2026) % 59
    np.random.shuffle(c_indices)
    df_claims_2026_sel['Claim_Date'] = claim_start_2026 + pd.to_timedelta(c_indices, unit='D')
    df_claims_2026_sel['Claim_Amount'] = 10_000
    
    # Claim type 2 if they claimed in 2025
    claimed_25_vids = set(df_claims_2025['Vehicle_ID'])
    df_claims_2026_sel['Claim_Type'] = df_claims_2026_sel['Vehicle_ID'].map(
        lambda x: 2 if x in claimed_25_vids else 1
    )
    
    df_claims = pd.concat([df_claims_2025, df_claims_2026_sel], ignore_index=True)
    df_claims['Claim_ID'] = np.arange(1, len(df_claims) + 1)
    
    # Cleanup
    cols_claims = ['Claim_ID', 'Customer_ID', 'Vehicle_ID', 'Claim_Amount', 'Claim_Date', 'Claim_Type']
    df_claims = df_claims[cols_claims]
    
    return df_policies, df_claims

def perform_validation(df_policies, df_claims):
    print("\n--- VALIDATION ---")
    print(f"Total Policies: {len(df_policies)}")
    tdist = df_policies['Policy_Tenure'].value_counts(normalize=True).sort_index().to_dict()
    print("Tenure distribution:", tdist)
    print(f"Claims in 2025: {len(df_claims[df_claims['Claim_Date'].dt.year == 2025])}")
    print(f"Claims in 2026: {len(df_claims[df_claims['Claim_Date'].dt.year == 2026])}")

def run_analytics(df_policies, df_claims):
    print("\n--- ANALYTICS ---")
    
    # 1. Total Premium 2024
    total_premium = df_policies['Premium'].sum()
    print(f"Total Premium collected in 2024: INR {total_premium:,.2f}")
    
    # 2. Claim Cost 2025/2026
    costs = df_claims.groupby(df_claims['Claim_Date'].dt.year)['Claim_Amount'].sum()
    print("Annual Claim Costs:\n", costs)
    
    # Monthly Breakdown
    df_claims['Claim_Month'] = df_claims['Claim_Date'].dt.month
    df_claims['Claim_Year'] = df_claims['Claim_Date'].dt.year
    monthly = df_claims.groupby(['Claim_Year', 'Claim_Month'])['Claim_Amount'].sum().unstack(fill_value=0)
    print("\nMonthly Claim Cost Breakdown:\n", monthly)
    
    # 3. Ratio by Tenure
    df_merged = df_policies.merge(df_claims.groupby('Vehicle_ID')['Claim_Amount'].sum().reset_index(), 
                                  on='Vehicle_ID', how='left').fillna(0)
    # Using lambda with x[col].sum() instead of whole df to avoid grouping issues
    ratio_tenure = df_merged.groupby('Policy_Tenure').apply(lambda x: x['Claim_Amount'].sum() / x['Premium'].sum())
    print("\nClaim-to-Premium Ratio by Tenure:\n", ratio_tenure)
    
    # 4. Ratio by Month
    ratio_month = df_merged.groupby(df_merged['Policy_Purchase_Date'].dt.month).apply(
        lambda x: x['Claim_Amount'].sum() / x['Premium'].sum()
    )
    
    # 5. Future Liability
    claimed_ids = set(df_claims['Vehicle_ID'])
    future_liability = (len(df_policies) - len(claimed_ids)) * 10_000
    print(f"\nEstimated Future Claim Liability: INR {future_liability:,.2f}")
    
    # 6. Premium Earned Analysis (Feb 28, 2026)
    cutoff = pd.Timestamp('2026-02-28')
    df_policies['Days_Elapsed'] = (cutoff - df_policies['Policy_Start_Date']).dt.days.clip(lower=0)
    df_policies['Total_Days'] = df_policies['Policy_Tenure'] * 365
    df_policies['Earned_Days'] = np.minimum(df_policies['Days_Elapsed'], df_policies['Total_Days'])
    df_policies['Earned_Premium'] = (df_policies['Premium'] / df_policies['Total_Days']) * df_policies['Earned_Days']
    
    total_earned = df_policies['Earned_Premium'].sum()
    print(f"Total Earned Premium by Feb 28, 2026: INR {total_earned:,.2f}")
    
    total_unearned = total_premium - total_earned
    monthly_expected = total_unearned / 46
    print(f"Monthly Expected Premium (next 46 mo): INR {monthly_expected:,.2f}")

    # Advanced Insurance Metrics
    total_claims_val = df_claims['Claim_Amount'].sum()
    loss_ratio = total_claims_val / total_earned
    claim_frequency = (len(df_claims) / len(df_policies)) * 100
    claim_severity = df_claims['Claim_Amount'].mean()
    
    print("\n--- PORTFOLIO METRICS ---")
    print(f"Loss Ratio (Earned Basis): {loss_ratio:.2%}")
    print(f"Claim Frequency: {claim_frequency:.2f}%")
    print(f"Claim Severity: INR {claim_severity:,.2f}")
    
    return df_policies, df_claims, ratio_tenure, ratio_month, total_earned

def create_visuals(df_policies, df_claims, ratio_tenure, ratio_month):
    print("\nCreating visualizations...")
    # 1. Monthly Claims
    plt.figure(figsize=(10, 5))
    df_claims.groupby(df_claims['Claim_Date'].dt.to_period('M')).size().plot(marker='o', color='darkblue')
    plt.title('Monthly Claims Trend (2025-2026)')
    plt.grid(True, alpha=0.3)
    plt.savefig('claims_trend.png')
    
    # 2. Loss Ratio by Tenure
    plt.figure(figsize=(8, 5))
    ratio_tenure.plot(kind='bar', color='coral')
    plt.title('Claim-to-Premium Ratio (Loss Ratio) by Tenure')
    plt.savefig('loss_tenure.png')
    
    # 3. Policy Distribution
    plt.figure(figsize=(6, 6))
    df_policies['Policy_Tenure'].value_counts().sort_index().plot(kind='pie', autopct='%1.1f%%', colors=['#ff9999','#66b3ff','#99ff99','#ffcc99'])
    plt.title('Policy Tenure Distribution')
    plt.savefig('tenure_dist.png')
    
    # 4. Monthly Premium vs Claims
    plt.figure(figsize=(10, 5))
    ratio_month.plot(marker='s', color='green')
    plt.title('Loss Ratio by Purchase Month')
    plt.xlabel('Month of Purchase (2024)')
    plt.savefig('loss_month.png')

def risk_scenario(df_policies, df_claims):
    print("\n--- RISK SCENARIO (5% Freq Increase/Year) ---")
    current_freq = len(df_claims) / len(df_policies)
    impacted_freq = current_freq * 1.05
    future_cost_increase = (impacted_freq - current_freq) * len(df_policies) * 10_000
    print(f"Base Frequency: {current_freq:.4%}")
    print(f"Stressed Frequency: {impacted_freq:.4%}")
    print(f"Projected Liability Increase: INR {future_cost_increase:,.2f}")

if __name__ == "__main__":
    import json
    df_p, df_c = generate_insurance_data()
    perform_validation(df_p, df_c)
    df_p, df_c, r_tenure, r_month, t_earned = run_analytics(df_p, df_c)
    create_visuals(df_p, df_c, r_tenure, r_month)
    
    # Save metrics to JSON for report structure
    total_claims_val = df_c['Claim_Amount'].sum()
    metrics = {
        "total_premium_2024": float(df_p['Premium'].sum()),
        "annual_claim_costs": df_c.groupby(df_c['Claim_Date'].dt.year)['Claim_Amount'].sum().to_dict(),
        "loss_ratio_earned": float(total_claims_val / t_earned),
        "claim_frequency": float((len(df_c) / len(df_p)) * 100),
        "claim_severity": float(df_c['Claim_Amount'].mean()),
        "future_liability": float((len(df_p) - len(set(df_c['Vehicle_ID']))) * 10_000),
        "total_earned_premium": float(t_earned),
        "ratio_by_tenure": r_tenure.to_dict()
    }
    with open('final_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    risk_scenario(df_p, df_c)
    
    # Export samples
    df_p.head(10).to_csv('sample_policies.csv', index=False)
    df_c.head(10).to_csv('sample_claims.csv', index=False)
    
    print("\nProcess complete. All files generated.")
