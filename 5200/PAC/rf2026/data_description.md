# Input schema

- `analysis_data.csv`: labeled customers, with `customer_id`, 18 predictors and `future_spend` in USD.
- `scoring_data.csv`: the same input schema without `future_spend`.
- `submission_file_1.csv`: organizer-provided format example with `customer_id,future_spend`.

The predictors are `age`, `gender`, `income`, `region`, `tenure_months`, `preferred_category`, `device_type`, `membership_program`, `purchase_frequency`, `average_order_value`, `recency_days`, `return_rate`, `support_tickets`, `promo_code_usage`, `newsletter_subscriber`, `avg_session_duration`, `pages_per_session`, and `satisfaction_score`.

The observed membership tiers are Basic, Silver, Gold and Platinum. Missing income, return rate and device values are handled explicitly. The target is spending over the subsequent 12 months.

Obtain the original files through the course. They are not included in this public repository.
