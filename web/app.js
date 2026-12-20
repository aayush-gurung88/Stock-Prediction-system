const state = {
  data: null,
  history: null,
  backtestHistory: null,
  sentiment: null,
  model: "LSTM",
  symbol: null,
  chart: null,
  timeframeDays: 60,
  theme: localStorage.getItem('theme') || 'light',
  favorites: JSON.parse(localStorage.getItem('favorites') || '[]'),
  allSymbols: [],
  autoRefreshInterval: null,
  searchTerm: '',
};

const COMPANY_NAMES = {
  NEPSE: 'NEPSE Index', NABIL: 'Nabil Bank Limited', NICA: 'NIC Asia Bank', SBI: 'Nepal SBI Bank',
  EBL: 'Everest Bank', KBL: 'Kumari Bank', ADBL: 'Agricultural Development Bank',
  CHCL: 'Chilime Hydropower', UPPER: 'Upper Tamakoshi', NHPC: 'National Hydro Power',
  API: 'API Power', SHPC: 'Sanima Mai Hydropower', GUFL: 'Gurkhas Finance', GFCL: 'Goodwill Finance',
  NLIC: 'Nepal Life Insurance', SICL: 'Shikhar Insurance', HEI: 'Himalayan Everest Insurance',
  OHL: 'Oriental Hotels', SHL: 'Soaltee Hotel',
};

const elements = {
  select: document.getElementById("symbol-select"),
  toggles: document.querySelectorAll(".toggle"),
  timeframeBtns: document.querySelectorAll(".timeframe-btn"),
  themeToggle: document.getElementById("theme-toggle"),
  stockSearch: document.getElementById("stock-search"),
  favoriteBtn: document.getElementById("favorite-btn"),
  favoritesList: document.getElementById("favorites-list"),
  refreshBtn: document.getElementById("refresh-btn"),
  exportBtn: document.getElementById("export-btn"),
  autoRefreshCheckbox: document.getElementById("auto-refresh"),
  totalStocks: document.getElementById("total-stocks"),
  bullishCount: document.getElementById("bullish-count"),
  bearishCount: document.getElementById("bearish-count"),
  marketStatus: document.getElementById("market-status"),
  marketTime: document.getElementById("market-time"),
  avgAccuracy: document.getElementById("avg-accuracy"),
  topGainer: document.getElementById("top-gainer"),
  topGainerChange: document.getElementById("top-gainer-change"),
  topLoser: document.getElementById("top-loser"),
  topLoserChange: document.getElementById("top-loser-change"),
  topGainersList: document.getElementById("top-gainers-list"),
  topLosersList: document.getElementById("top-losers-list"),
  predOpen: document.getElementById("pred-open"),
  predHigh: document.getElementById("pred-high"),
  predLow: document.getElementById("pred-low"),
  predClose: document.getElementById("pred-close"),
  predClose2: document.getElementById("pred-close-2"),
  predChange: document.getElementById("pred-change"),
  predDate: document.getElementById("pred-date"),
  predModel: document.getElementById("pred-model"),
  signalText: document.getElementById("signal-text"),
  signalDesc: document.getElementById("signal-desc"),
  signalBadge: document.getElementById("signal-badge"),
  signalIcon: document.getElementById("signal-icon"),
  trendIndicator: document.getElementById("trend-indicator"),
  chartCanvas: document.getElementById("price-chart"),
  chartTitle: document.getElementById("chart-title"),
  chartSubtitle: document.getElementById("chart-subtitle"),
  chartStatus: document.getElementById("chart-status"),
  chartLoader: document.getElementById("chart-loader"),
  modelAccuracy: document.getElementById("model-accuracy"),
  modelMae: document.getElementById("model-mae"),
  modelConfidence: document.getElementById("model-confidence"),
  updatedTime: document.getElementById("updated-time"),
  dataStatus: document.getElementById("data-status"),
  lastUpdated: document.getElementById("last-updated"),
  watchlist: document.getElementById("watchlist"),
  topGainerTwo: document.getElementById("top-gainer-two"),
  topGainerTwoChange: document.getElementById("top-gainer-two-change"),
  gainerOnePrice: document.getElementById("gainer-one-price"),
  gainerTwoPrice: document.getElementById("gainer-two-price"),
  loserOnePrice: document.getElementById("loser-one-price"),
  sidebar: document.getElementById("sidebar"),
  menuBtn: document.getElementById("menu-btn"),
  sentimentTitle: document.getElementById("sentiment-title"),
  sentimentContext: document.getElementById("sentiment-context"),
  sentimentBadge: document.getElementById("sentiment-badge"),
  sentimentScore: document.getElementById("sentiment-score"),
  sentimentCount: document.getElementById("sentiment-count"),
  sentimentWindow: document.getElementById("sentiment-window"),
  sentimentUpdated: document.getElementById("sentiment-updated"),
  sentimentHeadlines: document.getElementById("sentiment-headlines"),
};

function formatValue(value) {
  if (value === null || Number.isNaN(value)) {
    return "--";
  }
  return value.toFixed(2);
}

function formatPct(value) {
  if (value === null || Number.isNaN(value)) {
    return "--";
  }
  return `${value.toFixed(2)}%`;
}

// Nepal Stock Exchange circuit breaker: plus or minus 10 percent daily cap.
const CIRCUIT_CAP = 10;

function clampChangePct(changePct) {
  // Clamp change_pct to the daily circuit-breaker range.
  return Math.max(-CIRCUIT_CAP, Math.min(CIRCUIT_CAP, changePct));
}

function applyCircuitBreaker(item) {
  if (!item || !item.today_close) {
    return item;
  }
  
  const today_close = item.today_close;
  const upper_limit = today_close * (1 + CIRCUIT_CAP / 100);
  const lower_limit = today_close * (1 - CIRCUIT_CAP / 100);
  
  // Cap predicted OHLC
  const capped_open = Math.min(upper_limit, Math.max(lower_limit, item.predicted_open));
  const capped_high = Math.min(upper_limit, Math.max(lower_limit, item.predicted_high));
  const capped_low = Math.min(upper_limit, Math.max(lower_limit, item.predicted_low));
  const capped_close = Math.min(upper_limit, Math.max(lower_limit, item.predicted_close));
  
  // Recompute change
  const change = capped_close - today_close;
  const change_pct = (change / today_close) * 100;
  
  return {
    ...item,
    predicted_open: capped_open,
    predicted_high: capped_high,
    predicted_low: capped_low,
    predicted_close: capped_close,
    change: change,
    change_pct: change_pct,
  };
}

function getSignal(changePct) {
  if (changePct === null || Number.isNaN(changePct)) {
    return { text: "No signal", desc: "Prediction data unavailable.", type: "neutral" };
  }
  if (changePct > 0.2) {
    return { text: "Bullish", desc: "Strong upward movement expected.", type: "bullish" };
  }
  if (changePct < -0.2) {
    return { text: "Bearish", desc: "Downward movement expected.", type: "bearish" };
  }
  return { text: "Neutral", desc: "Sideways movement expected.", type: "neutral" };
}

function updateUI() {
  if (!state.data || !state.symbol) {
    return;
  }

  renderSentiment();

  const item = getPredictionItem(state.model, state.symbol);

  if (!item) {
    elements.predOpen.textContent = "--";
    elements.predHigh.textContent = "--";
    elements.predLow.textContent = "--";
    elements.predClose.textContent = "--";
    elements.predClose2.textContent = "--";
    elements.predChange.textContent = "--";
    elements.predDate.textContent = "--";
    elements.predModel.textContent = `${state.model} model`;
    elements.signalText.textContent = "No data";
    elements.signalDesc.textContent = "No prediction found for this stock.";
    elements.signalBadge.className = "signal-badge";
    elements.trendIndicator.textContent = "";
    
    // Update global stats even when current stock has no data
    updateQuickStats();
    updateMarketOverview();
    updateTopStocks();
    return;
  }

  const changePct = item.change_pct;
  const signal = getSignal(changePct);
  
  // Apply the daily circuit-breaker limit.
  const cappedItem = applyCircuitBreaker(item);

  // Update prediction values with capped prices
  elements.predOpen.textContent = formatValue(cappedItem.predicted_open);
  elements.predHigh.textContent = formatValue(cappedItem.predicted_high);
  elements.predLow.textContent = formatValue(cappedItem.predicted_low);
  elements.predClose.textContent = formatValue(cappedItem.predicted_close);
  elements.predClose2.textContent = formatValue(cappedItem.predicted_close);
  elements.predChange.textContent = `Change: ${formatValue(cappedItem.change)} (${formatPct(cappedItem.change_pct)})`;
  
  // Update date
  // Prediction files now store the actual target trading date. Display the
  // ISO date directly so Nepal's UTC offset cannot move it back one day.
  elements.predDate.textContent = item.date || "--";
  elements.predModel.textContent = `${state.model} model`;
  
  // Update signal with visual indicators
  elements.signalText.textContent = signal.text;
  elements.signalDesc.textContent = ['LSTM', 'XGBoost'].includes(state.model) && item.forecast_variant === 'market_sentiment_input_v1'
    ? item.sentiment_available
      ? `${state.model} uses market sentiment ${formatSentimentScore(item.market_sentiment)} available before ${item.sentiment_input_date}.`
      : `${state.model} uses a missing-news indicator for this forecast.`
    : signal.desc;
  elements.signalBadge.className = `signal-badge ${signal.type}`;
  
  // Update trend indicator
  if (changePct > 0) {
    elements.trendIndicator.textContent = "Up";
    elements.trendIndicator.className = "trend-indicator up";
  } else if (changePct < 0) {
    elements.trendIndicator.textContent = "Down";
    elements.trendIndicator.className = "trend-indicator down";
  } else {
    elements.trendIndicator.textContent = "";
    elements.trendIndicator.className = "trend-indicator";
  }
  
  // Update performance metrics
  updatePerformanceMetrics(cappedItem);
  
  // Update model button badges to show recommended model
  updateModelBadges(cappedItem);
  
  // Update quick stats and overview
  updateQuickStats();
  updateMarketOverview();
  updateTopStocks();

  updateChart(cappedItem);
}

function sentimentClass(label) {
  return String(label || "Neutral").toLowerCase();
}

function formatSentimentScore(value) {
  const score = Number(value);
  if (!Number.isFinite(score)) return "0.00";
  return `${score > 0 ? "+" : ""}${score.toFixed(2)}`;
}

function formatSentimentTimestamp(timestamp) {
  if (!timestamp) return "--";
  const date = new Date(timestamp);
  return Number.isNaN(date.getTime()) ? timestamp : date.toLocaleString();
}

function getSentimentForSymbol(symbol) {
  const payload = state.sentiment;
  if (!payload) return { summary: null, usingMarket: false };
  const market = payload.market_sentiment || payload.symbols?.NEPSE || null;
  const specific = payload.symbols?.[symbol];
  if (specific && Number(specific.article_count) > 0) {
    return { summary: specific, usingMarket: symbol !== "NEPSE" ? false : true };
  }
  return { summary: market, usingMarket: symbol !== "NEPSE" };
}

function renderSentiment() {
  if (!elements.sentimentHeadlines) return;
  const { summary, usingMarket } = getSentimentForSymbol(state.symbol);
  const payload = state.sentiment;
  const label = summary?.label || "Neutral";
  const headlines = Array.isArray(summary?.top_headlines) ? summary.top_headlines.slice(0, 4) : [];

  elements.sentimentTitle.textContent = `${state.symbol || "NEPSE"} sentiment`;
  elements.sentimentContext.textContent = !payload
    ? "Sentiment data is unavailable."
    : state.symbol === "NEPSE"
      ? "Showing overall NEPSE market coverage."
    : usingMarket
      ? "No matched company headlines; showing NEPSE market coverage."
      : "Recent headlines matched to the selected symbol.";
  elements.sentimentBadge.textContent = label;
  elements.sentimentBadge.className = `sentiment-badge ${sentimentClass(label)}`;
  elements.sentimentScore.textContent = formatSentimentScore(summary?.score);
  elements.sentimentCount.textContent = String(summary?.article_count || 0);
  elements.sentimentWindow.textContent = `${payload?.window_hours || 24}h${payload?.window_hours === 72 ? " Weekend" : ""}`;
  elements.sentimentUpdated.textContent = `Updated: ${formatSentimentTimestamp(payload?.updated_at)}`;
  elements.sentimentHeadlines.replaceChildren();

  if (!headlines.length) {
    const empty = document.createElement("p");
    empty.className = "sentiment-empty";
    empty.textContent = payload
      ? "No recent headlines are available for this view."
      : "Sentiment headlines will appear after the next update.";
    elements.sentimentHeadlines.appendChild(empty);
    return;
  }

  headlines.forEach((headline) => {
    const item = document.createElement("article");
    item.className = "sentiment-headline";
    const link = document.createElement("a");
    link.textContent = headline.title || "Untitled headline";
    try {
      const url = new URL(headline.url, window.location.href);
      if (url.protocol === "http:" || url.protocol === "https:") {
        link.href = url.href;
        link.target = "_blank";
        link.rel = "noreferrer";
      }
    } catch (_) {
      link.removeAttribute("href");
    }
    const details = document.createElement("div");
    details.className = "headline-details";
    const source = document.createElement("span");
    source.className = "source-tag";
    source.textContent = headline.source || "News";
    const headlineLabel = document.createElement("span");
    headlineLabel.className = `headline-label ${sentimentClass(headline.label)}`;
    headlineLabel.textContent = headline.label || "Neutral";
    details.append(source, headlineLabel);
    item.append(link, details);
    elements.sentimentHeadlines.appendChild(item);
  });
}

function getPredictionItem(model, symbol) {
  if (!state.data) {
    return null;
  }

  if (state.data.models && state.data.models[model]) {
    return state.data.models[model][symbol] || null;
  }

  if (state.data.stocks && state.data.stocks[symbol]) {
    const stock = state.data.stocks[symbol];
    const prediction = stock.predictions ? stock.predictions[model] : null;
    if (!prediction) {
      return null;
    }

    const predictedClose = prediction.close;
    const todayClose = stock.today_close;
    const change = (predictedClose !== null && todayClose !== null)
      ? predictedClose - todayClose
      : null;
    const changePct = (change !== null && todayClose)
      ? (change / todayClose) * 100
      : null;

    return {
      date: stock.date,
      today_close: todayClose,
      predicted_open: prediction.open,
      predicted_high: prediction.high,
      predicted_low: prediction.low,
      predicted_close: predictedClose,
      change: change,
      change_pct: changePct,
      recommended_model: stock.recommended_model,
      lstm_mae: stock.lstm_mae,
      xgboost_mae: stock.xgboost_mae,
    };
  }

  return null;
}

function getHistoryForSymbol(symbol) {
  if (state.backtestHistory && state.backtestHistory.symbols && state.backtestHistory.symbols[symbol]) {
    return { data: state.backtestHistory.symbols[symbol], source: "backtest" };
  }
  if (!state.history || !state.history.symbols) {
    return null;
  }
  if (!state.history.symbols[symbol]) {
    return null;
  }
  return { data: state.history.symbols[symbol], source: "history" };
}

function normalizeSeries(series, length) {
  if (!Array.isArray(series)) {
    return new Array(length).fill(null);
  }
  const normalized = series.slice(0, length);
  while (normalized.length < length) {
    normalized.push(null);
  }
  return normalized;
}

function updateChart(item) {
  const historyPayload = getHistoryForSymbol(state.symbol);
  const history = historyPayload ? historyPayload.data : null;
  
  if (!history || !history.dates || !history.close || history.close.length === 0) {
    elements.chartTitle.textContent = `${state.symbol} price`;
    elements.chartSubtitle.textContent = `${state.model} trend`;
    elements.chartStatus.textContent = "History data not available yet.";
    if (state.chart) {
      state.chart.destroy();
      state.chart = null;
    }
    return;
  }

  // Show loader
  elements.chartLoader.classList.add('active');
  
  // Apply timeframe filter
  const allLabels = history.dates.slice();
  const allActual = history.close.slice();
  const allPredicted = history.predicted ? history.predicted[state.model] : null;
  
  const startIndex = Math.max(0, allLabels.length - state.timeframeDays);
  const labels = allLabels.slice(startIndex);
  const actualSeries = normalizeSeries(allActual.slice(startIndex), labels.length);
  const predictedHistory = allPredicted ? allPredicted.slice(startIndex) : null;
  const predictedSeries = normalizeSeries(predictedHistory, labels.length);
  const hasPredictedHistory = predictedSeries.some((value) => value !== null);

  const sourceLabel = historyPayload && historyPayload.source === "backtest"
    ? "Backtest"
    : "Historical";
  elements.chartTitle.textContent = `${state.symbol} Close Price`;
  elements.chartSubtitle.textContent = `${sourceLabel} (${state.timeframeDays}D)`;
  
  if (!predictedHistory) {
    elements.chartStatus.textContent = "Predicted history not available yet.";
  } else if (!hasPredictedHistory) {
    elements.chartStatus.textContent = "No predicted history for this model.";
  } else {
    elements.chartStatus.textContent = "";
  }
  if (state.data?.models?.[state.model === 'Ensemble' ? 'XGBoost' : state.model]?.[state.symbol]?.forecast_variant === 'market_sentiment_input_v1') {
    elements.chartStatus.textContent = 'Historical backtest uses price-only models; the current forecast includes sentiment.';
  }

  const config = {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Actual Close",
          data: actualSeries,
          borderColor: state.theme === 'dark' ? "#34d399" : "#10b981",
          backgroundColor: state.theme === 'dark' ? "rgba(52, 211, 153, 0.14)" : "rgba(16, 185, 129, 0.08)",
          borderWidth: 2.5,
          pointRadius: 0,
          pointHoverRadius: 6,
          tension: 0.3,
          fill: true,
        },
        {
          label: `${state.model} Predicted`,
          data: predictedSeries,
          borderColor: "#f59e0b",
          backgroundColor: "rgba(245, 158, 11, 0.06)",
          borderWidth: 2.5,
          pointRadius: 2,
          pointHoverRadius: 6,
          borderDash: [6, 4],
          tension: 0.25,
          fill: true,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: {
        mode: 'index',
        intersect: false,
      },
      plugins: {
        legend: {
          labels: {
            color: state.theme === 'dark' ? "#f4f2ec" : "#212529",
            usePointStyle: true,
            pointStyle: "circle",
            padding: 15,
            font: {
              size: 12,
              weight: '500'
            }
          },
        },
        tooltip: {
          mode: "index",
          intersect: false,
          backgroundColor: '#1e242b',
          titleColor: '#ffffff',
          bodyColor: '#dbe2ea',
          borderColor: '#1e242b',
          borderWidth: 1,
          padding: 12,
          displayColors: true,
          callbacks: {
            label: function(context) {
              let label = context.dataset.label || '';
              if (label) {
                label += ': Rs ';
              }
              if (context.parsed.y !== null) {
                label += context.parsed.y.toFixed(2);
              }
              return label;
            }
          }
        },
      },
      scales: {
        x: {
          ticks: {
            color: state.theme === 'dark' ? "#b4b3ad" : "#6c757d",
            maxRotation: 0,
            autoSkip: true,
            maxTicksLimit: 8,
          },
          grid: {
            color: state.theme === 'dark' ? "rgba(255, 255, 255, 0.08)" : "#e5e7eb",
            drawBorder: false,
          },
        },
        y: {
          ticks: {
            color: state.theme === 'dark' ? "#b4b3ad" : "#6c757d",
            callback: function(value) {
              return 'Rs ' + value.toFixed(0);
            }
          },
          grid: {
            color: state.theme === 'dark' ? "rgba(255, 255, 255, 0.08)" : "#e5e7eb",
            drawBorder: false,
          },
        },
      },
      animation: {
        duration: 750,
        easing: 'easeInOutQuart',
      },
    },
  };

  setTimeout(() => {
    if (state.chart) {
      // Update dataset labels explicitly to ensure legend updates
      state.chart.data.labels = config.data.labels;
      state.chart.data.datasets[0].data = config.data.datasets[0].data;
      state.chart.data.datasets[0].label = config.data.datasets[0].label;
      state.chart.data.datasets[1].data = config.data.datasets[1].data;
      state.chart.data.datasets[1].label = config.data.datasets[1].label;
      state.chart.options = config.options;
      state.chart.update('active');
    } else if (elements.chartCanvas) {
      state.chart = new Chart(elements.chartCanvas, config);
    }
    elements.chartLoader.classList.remove('active');
  }, 300);
}

function updateModelBadges(item) {
  const recommended = item.recommended_model;
  const lstmMae = item.lstm_mae;
  const xgboostMae = item.xgboost_mae;
  
  elements.toggles.forEach((btn) => {
    const modelName = btn.dataset.model;
    
    // Remove existing badges
    const existingBadge = btn.querySelector('.recommend-badge');
    if (existingBadge) {
      existingBadge.remove();
    }
    
    // Add badge to recommended model (not for Ensemble)
    if (recommended && modelName === recommended && modelName !== 'Ensemble') {
      const badge = document.createElement('span');
      badge.className = 'recommend-badge';
      badge.textContent = ' \u2b50';
      
      // Add tooltip with accuracy info
      let title = `Best for ${state.symbol}`;
      if (lstmMae !== null && xgboostMae !== null) {
        const mae = modelName === 'LSTM' ? lstmMae : xgboostMae;
        title += ` (MAE: \u00b1${mae.toFixed(2)} Rs)`;
      }
      badge.title = title;
      btn.appendChild(badge);
    }
  });
}

function updatePerformanceMetrics(item) {
  const accuracyLabel = document.getElementById('accuracy-label');
  const withinRow = document.getElementById('within-one-row');
  const withinValue = document.getElementById('within-one-value');
  const metricsNote = document.getElementById('metrics-note');
  if ((['LSTM', 'XGBoost'].includes(state.model) && item.forecast_variant === 'market_sentiment_input_v1') || state.model === 'Ensemble') {
    const evaluation = item.evaluation;
    accuracyLabel.textContent = 'Direction accuracy';
    withinRow.hidden = false;
    elements.modelAccuracy.textContent = evaluation ? `${evaluation.directional_accuracy_pct.toFixed(1)}%` : '--';
    elements.modelMae.textContent = evaluation ? `${state.symbol === 'NEPSE' ? '' : 'Rs '}${evaluation.close_mae.toFixed(2)}${state.symbol === 'NEPSE' ? ' pts' : ''}` : '--';
    elements.modelConfidence.textContent = 'Not calibrated';
    withinValue.textContent = evaluation ? `${evaluation.within_one_pct.toFixed(1)}%` : '--';
    metricsNote.textContent = evaluation ? `Held-out test: ${evaluation.test_samples} forecasts (${evaluation.input_start} to ${evaluation.input_end} input dates)` : 'Evaluation unavailable';
    elements.updatedTime.textContent = item.date ? `Forecast: ${item.date}` : 'Forecast: --';
    return;
  }
  accuracyLabel.textContent = 'Accuracy';
  withinRow.hidden = true;
  metricsNote.textContent = '';
  const mae = state.model === 'LSTM' ? item.lstm_mae : item.xgboost_mae;
  
  // Calculate accuracy based on MAE (lower MAE = higher accuracy)
  let accuracy = "--";
  if (mae !== null && item.today_close) {
    const accuracyPct = Math.max(0, Math.min(100, 100 - (mae / item.today_close * 100)));
    accuracy = accuracyPct.toFixed(1) + "%";
  }
  
  // Calculate confidence (inverse of MAE percentage)
  let confidence = "--";
  if (mae !== null && item.today_close) {
    const errorPct = (mae / item.today_close * 100);
    if (errorPct < 2) confidence = "High";
    else if (errorPct < 5) confidence = "Medium";
    else confidence = "Low";
  }
  
  elements.modelAccuracy.textContent = accuracy;
  elements.modelMae.textContent = mae !== null ? `\u00b1Rs ${mae.toFixed(2)}` : "--";
  elements.modelConfidence.textContent = confidence;
  
  // Update timestamp
  if (item.date) {
    const date = new Date(item.date);
    elements.updatedTime.textContent = `Updated: ${date.toLocaleDateString()}`;
  }
}

function setModel(model) {
  state.model = model;
  elements.toggles.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.model === model);
  });
  updateUI();
  updateMarketOverview();
  updateTopStocks();
}

function setSymbol(symbol) {
  state.symbol = symbol;
  if (elements.select) {
    elements.select.value = symbol;
  }
  updateFavoriteButton();
  updateUI();
  updateTopStocks();
}

function filterStocks(searchTerm) {
  state.searchTerm = searchTerm.trim().toLowerCase();
  const filtered = state.allSymbols.filter(symbol => 
    symbol.toLowerCase().includes(searchTerm.toLowerCase())
  );
  
  elements.select.innerHTML = "";
  filtered.forEach((symbol) => {
    const option = document.createElement("option");
    option.value = symbol;
    option.textContent = symbol;
    elements.select.appendChild(option);
  });
  
  if (filtered.length > 0 && !filtered.includes(state.symbol)) {
    setSymbol(filtered[0]);
  }
  updateTopStocks();
}

function toggleFavorite() {
  if (!state.symbol) return;
  
  const index = state.favorites.indexOf(state.symbol);
  if (index > -1) {
    state.favorites.splice(index, 1);
  } else {
    state.favorites.push(state.symbol);
  }
  
  localStorage.setItem('favorites', JSON.stringify(state.favorites));
  updateFavoriteButton();
  renderFavorites();
}

function updateFavoriteButton() {
  if (!elements.favoriteBtn || !state.symbol) return;
  
  const isFavorite = state.favorites.includes(state.symbol);
  elements.favoriteBtn.classList.toggle('active', isFavorite);
  elements.favoriteBtn.title = isFavorite ? 'Remove from favorites' : 'Add to favorites';
}

function renderFavorites() {
  if (!elements.favoritesList) return;
  
  elements.favoritesList.innerHTML = '';
  
  state.favorites.forEach(symbol => {
    const chip = document.createElement('div');
    chip.className = 'favorite-chip';
    chip.innerHTML = `
      <span>${symbol}</span>
      <span class="remove" data-symbol="${symbol}">x</span>
    `;
    
    chip.querySelector('span:first-child').addEventListener('click', () => {
      setSymbol(symbol);
    });
    
    chip.querySelector('.remove').addEventListener('click', (e) => {
      e.stopPropagation();
      const sym = e.target.dataset.symbol;
      state.favorites = state.favorites.filter(f => f !== sym);
      localStorage.setItem('favorites', JSON.stringify(state.favorites));
      renderFavorites();
      updateFavoriteButton();
    });
    
    elements.favoritesList.appendChild(chip);
  });
}

function updateQuickStats() {
  if (!state.data) return;
  
  const symbols = state.data.symbols || Object.keys(state.data.stocks || {});
  elements.totalStocks.textContent = symbols.length;
  
  let bullish = 0;
  let bearish = 0;
  
  symbols.forEach(symbol => {
    const item = getPredictionItem(state.model, symbol);
    if (item && item.change_pct !== null) {
      if (item.change_pct > 0.2) bullish++;
      else if (item.change_pct < -0.2) bearish++;
    }
  });
  
  elements.bullishCount.textContent = bullish;
  elements.bearishCount.textContent = bearish;
}

function updateMarketOverview() {
  if (!state.data) return;
  
  const nptParts = new Intl.DateTimeFormat('en-US', {
    timeZone: 'Asia/Kathmandu',
    weekday: 'short',
    hour: '2-digit',
    hourCycle: 'h23',
  }).formatToParts(new Date());
  const weekday = nptParts.find((part) => part.type === 'weekday')?.value;
  const hour = Number(nptParts.find((part) => part.type === 'hour')?.value);
  const isWeekend = weekday === 'Sat' || weekday === 'Sun';
  const isFridayAfterClose = weekday === 'Fri' && hour >= 15;

  if (isWeekend || isFridayAfterClose) {
    elements.marketStatus.textContent = "CLOSED";
    elements.marketStatus.style.color = "var(--muted)";
    elements.marketTime.textContent = "Next: MONDAY 11:00 AM";
  } else if (hour >= 11 && hour < 15) {
    elements.marketStatus.textContent = "OPEN";
    elements.marketStatus.style.color = "var(--success)";
    elements.marketTime.textContent = "Closes at 3:00 PM";
  } else {
    elements.marketStatus.textContent = "CLOSED";
    elements.marketStatus.style.color = "var(--muted)";
    elements.marketTime.textContent = "Next: Tomorrow 11:00 AM";
  }
  
  // Calculate average accuracy
  const symbols = state.data.symbols || Object.keys(state.data.stocks || {});
  let totalAccuracy = 0;
  let count = 0;
  
  symbols.forEach(symbol => {
    const item = getPredictionItem(state.model, symbol);
    if (item?.evaluation && Number.isFinite(item.evaluation.directional_accuracy_pct)) {
      totalAccuracy += item.evaluation.directional_accuracy_pct;
      count++;
    }
  });
  
  elements.avgAccuracy.textContent = count ? (totalAccuracy / count).toFixed(1) + "%" : "--";
  elements.avgAccuracy.title = `Average held-out direction accuracy across ${count} tracked symbols`;
  
  // Find top gainer and loser
  let maxChange = -Infinity;
  let minChange = Infinity;
  let topGainerSym = "--";
  let topLoserSym = "--";
  let topGainerVal = 0;
  let topLoserVal = 0;
  
  symbols.forEach(symbol => {
    // Skip NEPSE from top gainer/loser calculations
    if (symbol === 'NEPSE') return;
    
    const item = getPredictionItem(state.model, symbol);
    if (item && item.change_pct !== null && !isNaN(item.change_pct)) {
      const capped_pct = clampChangePct(item.change_pct);
      if (capped_pct > maxChange) {
        maxChange = capped_pct;
        topGainerSym = symbol;
        topGainerVal = capped_pct;
      }
      if (capped_pct < minChange) {
        minChange = capped_pct;
        topLoserSym = symbol;
        topLoserVal = capped_pct;
      }
    }
  });
  
  elements.topGainer.textContent = topGainerSym;
  elements.topGainerChange.textContent = topGainerVal > 0 ? `+${topGainerVal.toFixed(2)}%` : "--";
  elements.topGainerChange.style.color = "var(--success)";
  
  elements.topLoser.textContent = topLoserSym;
  elements.topLoserChange.textContent = topLoserVal < 0 ? `${topLoserVal.toFixed(2)}%` : "--";
  elements.topLoserChange.style.color = "var(--danger)";
}

function updateTopStocks() {
  if (!state.data) return;
  
  const symbols = state.data.symbols || Object.keys(state.data.stocks || {});
  const stocksWithChanges = [];
  
  symbols.forEach(symbol => {
    // Skip NEPSE from top stocks list
    if (symbol === 'NEPSE') return;
    
    const item = getPredictionItem(state.model, symbol);
    if (item && item.change_pct !== null && !isNaN(item.change_pct)) {
      const capped_pct = clampChangePct(item.change_pct);
      stocksWithChanges.push({
        symbol,
        changePct: capped_pct,
        predictedClose: item.predicted_close,
        model: state.model,
      });
    }
  });
  
  // Sort and get top 5 gainers and losers
  const gainers = stocksWithChanges
    .filter(s => s.changePct > 0)
    .sort((a, b) => b.changePct - a.changePct)
    .slice(0, 5);
  
  const losers = stocksWithChanges
    .filter(s => s.changePct < 0)
    .sort((a, b) => a.changePct - b.changePct)
    .slice(0, 5);
  
  // Render gainers
  elements.topGainersList.innerHTML = '';
  gainers.forEach((stock, index) => {
    const item = document.createElement('div');
    item.className = 'stock-item';
    item.innerHTML = `
      <div class="stock-item-left">
        <div class="stock-rank">${index + 1}</div>
        <div>
          <div class="stock-symbol">${stock.symbol}</div>
          <div class="stock-model">${stock.model}</div>
        </div>
      </div>
      <div class="stock-item-right">
        <div class="stock-change positive">+${stock.changePct.toFixed(2)}%</div>
        <div class="stock-price">Rs ${stock.predictedClose.toFixed(2)}</div>
      </div>
    `;
    item.addEventListener('click', () => setSymbol(stock.symbol));
    elements.topGainersList.appendChild(item);
  });
  
  if (gainers.length === 0) {
    elements.topGainersList.innerHTML = '<div class="muted" style="padding: 20px; text-align: center;">No gainers predicted</div>';
  }
  
  // Render losers
  elements.topLosersList.innerHTML = '';
  losers.forEach((stock, index) => {
    const item = document.createElement('div');
    item.className = 'stock-item';
    item.innerHTML = `
      <div class="stock-item-left">
        <div class="stock-rank" style="background: rgba(242, 109, 109, 0.2); color: var(--danger);">${index + 1}</div>
        <div>
          <div class="stock-symbol">${stock.symbol}</div>
          <div class="stock-model">${stock.model}</div>
        </div>
      </div>
      <div class="stock-item-right">
        <div class="stock-change negative">${stock.changePct.toFixed(2)}%</div>
        <div class="stock-price">Rs ${stock.predictedClose.toFixed(2)}</div>
      </div>
    `;
    item.addEventListener('click', () => setSymbol(stock.symbol));
    elements.topLosersList.appendChild(item);
  });
  
  if (losers.length === 0) {
    elements.topLosersList.innerHTML = '<div class="muted" style="padding: 20px; text-align: center;">No losers predicted</div>';
  }

  const setHighlight = (symbolElement, changeElement, priceElement, stock, isGainer) => {
    if (!stock) {
      symbolElement.textContent = '--';
      changeElement.textContent = '--';
      priceElement.textContent = 'Rs --';
      return;
    }
    symbolElement.textContent = stock.symbol;
    changeElement.textContent = `${isGainer && stock.changePct > 0 ? '+' : ''}${stock.changePct.toFixed(2)}%`;
    priceElement.textContent = `Rs ${formatValue(stock.predictedClose)}`;
  };

  setHighlight(elements.topGainer, elements.topGainerChange, elements.gainerOnePrice, gainers[0], true);
  setHighlight(elements.topGainerTwo, elements.topGainerTwoChange, elements.gainerTwoPrice, gainers[1], true);
  setHighlight(elements.topLoser, elements.topLoserChange, elements.loserOnePrice, losers[0], false);
  renderWatchlist(stocksWithChanges);
}

function renderWatchlist(stocksWithChanges) {
  if (!elements.watchlist) return;

  const bySymbol = new Map(stocksWithChanges.map((stock) => [stock.symbol, stock]));
  const visibleSymbols = state.allSymbols.filter((symbol) => {
    const company = COMPANY_NAMES[symbol] || symbol;
    return symbol.toLowerCase().includes(state.searchTerm) || company.toLowerCase().includes(state.searchTerm);
  });

  elements.watchlist.innerHTML = '';
  visibleSymbols.forEach((symbol) => {
    const stock = bySymbol.get(symbol);
    const prediction = stock || getPredictionItem(state.model, symbol);
    const price = stock ? stock.predictedClose : prediction?.predicted_close;
    const change = stock ? stock.changePct : prediction?.change_pct;
    const changeClass = change > 0 ? 'positive' : change < 0 ? 'negative' : '';
    const changeText = Number.isFinite(change) ? `${change > 0 ? '+' : ''}${change.toFixed(2)}%` : '--';
    const row = document.createElement('button');
    row.type = 'button';
    row.className = `watch-row${symbol === state.symbol ? ' active' : ''}`;
    row.innerHTML = `<span><span class="ticker">${symbol}</span><span class="company">${COMPANY_NAMES[symbol] || 'NEPSE security'}</span></span><span class="watch-price"><b>Rs ${formatValue(price)}</b><span class="${changeClass}">${changeText}</span></span>`;
    row.addEventListener('click', () => setSymbol(symbol));
    elements.watchlist.appendChild(row);
  });

  if (!visibleSymbols.length) {
    elements.watchlist.innerHTML = '<p class="chart-status">No matching stocks.</p>';
  }
}

function exportPredictions() {
  if (!state.data) {
    alert('No data to export');
    return;
  }
  
  const symbols = state.data.symbols || Object.keys(state.data.stocks || {});
  let csv = 'Symbol,Model,Date,Predicted Open,Predicted High,Predicted Low,Predicted Close,Change,Change %,Signal\n';
  
  symbols.forEach(symbol => {
    ['LSTM', 'XGBoost', 'Ensemble'].forEach(model => {
      const item = getPredictionItem(model, symbol);
      if (item) {
        const signal = getSignal(item.change_pct);
        csv += `${symbol},${model},${item.date || ''},${formatValue(item.predicted_open)},${formatValue(item.predicted_high)},${formatValue(item.predicted_low)},${formatValue(item.predicted_close)},${formatValue(item.change)},${formatPct(item.change_pct)},${signal.text}\n`;
      }
    });
  });
  
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `nepse_predictions_${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  window.URL.revokeObjectURL(url);
}

function toggleAutoRefresh() {
  if (elements.autoRefreshCheckbox.checked) {
    // Refresh every 5 minutes
    state.autoRefreshInterval = setInterval(() => {
      loadData();
    }, 5 * 60 * 1000);
  } else {
    if (state.autoRefreshInterval) {
      clearInterval(state.autoRefreshInterval);
      state.autoRefreshInterval = null;
    }
  }
}

function setTimeframe(days) {
  state.timeframeDays = days;
  elements.timeframeBtns.forEach((btn) => {
    btn.classList.toggle("active", parseInt(btn.dataset.days) === days);
  });
  if (state.data && state.symbol) {
    const item = getPredictionItem(state.model, state.symbol);
    if (item) updateChart(item);
  }
}

function toggleTheme() {
  state.theme = state.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', state.theme);
  localStorage.setItem('theme', state.theme);
  
  // Update the theme label.
  const icon = elements.themeToggle.querySelector('.theme-icon');
  icon.textContent = state.theme === 'dark' ? 'L' : 'D';
  
  // Recreate chart with new theme
  if (state.chart && state.data && state.symbol) {
    const item = getPredictionItem(state.model, state.symbol);
    if (item) updateChart(item);
  }
}

function populateSymbols(symbols) {
  const sortedSymbols = symbols.slice().sort((a, b) => {
    if (a === "NEPSE") return -1;
    if (b === "NEPSE") return 1;
    return a.localeCompare(b);
  });

  state.allSymbols = sortedSymbols;
  elements.select.innerHTML = "";
  sortedSymbols.forEach((symbol) => {
    const option = document.createElement("option");
    option.value = symbol;
    option.textContent = symbol;
    elements.select.appendChild(option);
  });
  if (sortedSymbols.length) {
    setSymbol(sortedSymbols[0]);
  }
  renderFavorites();
  updateQuickStats();
  updateMarketOverview();
  updateTopStocks();
}

async function loadData() {
  try {
    const [predictionsResponse, historyResponse, backtestResponse, sentimentResponse] = await Promise.all([
      fetch("data/predictions.json", { cache: "no-store" }),
      fetch("data/history.json", { cache: "no-store" }),
      fetch("data/backtest_history.json", { cache: "no-store" }),
      fetch("data/sentiment.json", { cache: "no-store" }),
    ]);
    state.data = await predictionsResponse.json();
    state.history = historyResponse.ok ? await historyResponse.json() : null;
    state.backtestHistory = backtestResponse.ok ? await backtestResponse.json() : null;
    try {
      state.sentiment = sentimentResponse.ok ? await sentimentResponse.json() : null;
    } catch (_) {
      state.sentiment = null;
    }
    const symbols = state.data.symbols || Object.keys(state.data.stocks || {});
    populateSymbols(symbols || []);
    
    // Update last updated time
    const now = new Date();
    elements.lastUpdated.textContent = now.toLocaleTimeString();
  } catch (error) {
    elements.signalText.textContent = "Data missing";
    elements.signalDesc.textContent = "Run export_predictions.py to generate data.";
    elements.dataStatus.style.color = 'var(--danger)';
  }
}

// Initialize theme
document.documentElement.setAttribute('data-theme', state.theme);
if (elements.themeToggle) {
  const icon = elements.themeToggle.querySelector('.theme-icon');
  icon.textContent = state.theme === 'dark' ? 'L' : 'D';
}

// Event listeners
elements.toggles.forEach((btn) => {
  btn.addEventListener("click", () => setModel(btn.dataset.model));
});

elements.select.addEventListener("change", (event) => setSymbol(event.target.value));

elements.timeframeBtns.forEach((btn) => {
  btn.addEventListener("click", () => setTimeframe(parseInt(btn.dataset.days)));
});

if (elements.themeToggle) {
  elements.themeToggle.addEventListener("click", toggleTheme);
}

if (elements.stockSearch) {
  elements.stockSearch.addEventListener('input', (e) => {
    filterStocks(e.target.value);
  });
}

if (elements.favoriteBtn) {
  elements.favoriteBtn.addEventListener('click', toggleFavorite);
}

if (elements.refreshBtn) {
  elements.refreshBtn.addEventListener('click', () => {
    loadData();
  });
}

if (elements.exportBtn) {
  elements.exportBtn.addEventListener('click', exportPredictions);
}

if (elements.autoRefreshCheckbox) {
  elements.autoRefreshCheckbox.addEventListener('change', toggleAutoRefresh);
}

document.querySelectorAll('[data-nav-model]').forEach((button) => {
  button.addEventListener('click', () => {
    setModel(button.dataset.navModel);
    document.querySelectorAll('.nav-link').forEach((item) => item.classList.remove('active'));
    button.classList.add('active');
    document.getElementById('dashboard')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    elements.sidebar?.classList.remove('open');
  });
});

document.querySelectorAll('[data-scroll]').forEach((button) => {
  button.addEventListener('click', () => {
    document.getElementById(button.dataset.scroll)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    document.querySelectorAll('.nav-link').forEach((item) => item.classList.remove('active'));
    button.classList.add('active');
    elements.sidebar?.classList.remove('open');
  });
});

if (elements.menuBtn) {
  elements.menuBtn.addEventListener('click', () => elements.sidebar?.classList.toggle('open'));
}

loadData();
