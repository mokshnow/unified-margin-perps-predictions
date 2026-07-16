https://unified-margin-perps-predictions.streamlit.app/

Unified Margin Engine calculates margin requirements for perpetuals hedged with predictions or vice versa. If bets are inversely coorelated, it calculates how much margin can be unlocked for the user. The dashboard allows the user to select these perps: BTC, ETH, SOL, HYPE, ZEC, and these predictions: BTC/ETH/SOL at the end of 2026.

Here is the how the engine works:

-> You choose the crypto's spot price, IV, short/long perp, the total cost for the perp, the leverage for the perp, the outcome for the prediction, yes/no for the prediction, and total shares of the prediction.

-> The outcome you choose for the prediction will have a large impact on this engine. The 'BTC/ETH/SOL price at the end of 2026' prediction is essentially a cash-or-nothing option, so we can use the Black-Scholes formula for c/n option to calculate the theoritical price of this outcome. The outcomes on this particular market are ranges (BTC between X and Y), so a bull call spread. To calculate the price of this outcome, we do price of X - price of Y.

-> The most important part of this engine is determining the correlation between the perp and the prediction. We start by modeling their joint price behavior using a bivariate normal distribution. By applying Cholesky decomposition, we generate 90 days worth of correlated synthetic log returns for the crypto with its specific volatility. Then, we use the user's inputted spot price and work backwards to map the price from the synthetic returns. Using this 90-day synthetic price history, we calculate the theoretical price of the event contract on each previous day. We use the returns (not spot price) to find the correlation between the perp and prediction.

-> After calculating the coorelation, it calculates delta and gamma for the prediction. YES for predictions is positive delta and NO is negative delta. Then, we calculate the exposure for our prediction, and the exposure of the perp. If they are opposite, then we have an off-setting position (hedge).

-> Using the exposure of the perp and prediction, it calculates the VaR for both. 99% CI, and 5% haircut for perp and 12% haircut for the prediction.

-> After the VaR calculation, we calculate our unified margin requirement for the perp and prediction. Predictions have extreme tail-risk as the probability of the market approaches 0 or 1. This causes the delta of the prediction to be extremely volatile. To account for this, the engine calculates a gamma surcharge which increases the margin requirement when the spot price is near the edges of the outcome. The margin requirements is calculated using the Gaussian-Copula, because Copula models joint-tail dependency and can easily recognize when two positions are hedges.

-> Isolated Margin (doesn't consider correlation) = VaR of Perp + VaR of Prediction + Gamma Surcharge

-> Unified Margin (considers coorelation) = {(VaR of Perp)^2 + (VaR of Prediction)^2 + (2 * correlation * VaR of Perp * VaR of Prediction)} + Gamma Surcharge

-> Margin Unlocked = Isolated Margin - Unified Margin
