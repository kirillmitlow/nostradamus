import React, { useState } from 'react';
import axios from 'axios';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

function Dashboard() {
  const [file, setFile] = useState(null);
  const [forecastDays, setForecastDays] = useState(14);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);

  const handleFileChange = (e) => {
    setFile(e.target.files[0]);
  };

  const handleForecast = async () => {
    if (!file) {
      alert('Пожалуйста, выберите файл');
      return;
    }

    setLoading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const apiBaseUrl = process.env.REACT_APP_API_URL || 'http://localhost:8000';
      const response = await axios.post(`${apiBaseUrl}/api/v1/forecast/predict`, 
        formData,
        {
          headers: { 'Content-Type': 'multipart/form-data' }
        }
      );
      
      setResults(response.data);
      
    } catch (error) {
      alert('Ошибка: ' + (error.response?.data?.detail || error.message));
    } finally {
      setLoading(false);
    }
  };

  const prepareChartData = () => {
    if (!results) return [];
    
    const historical = results.chart_data.historical.map(item => ({
      date: item.date,
      historical: item.value,
      forecast: null
    }));
    
    const forecast = results.chart_data.forecast.slice(0, forecastDays).map(item => ({
      date: item.date,
      historical: null,
      forecast: item.value
    }));
    
    // Добавляем связующую точку, чтобы линия на графике не прерывалась
    if (historical.length > 0 && forecast.length > 0) {
      const lastHist = historical[historical.length - 1];
      forecast.unshift({
        date: lastHist.date,
        historical: null,
        forecast: lastHist.historical
      });
    }

    return [...historical, ...forecast];
  };

  const currentMetrics = (() => {
    if (!results) return null;
    const displayedForecast = results.chart_data.forecast.slice(0, forecastDays);
    const totalVolume = displayedForecast.reduce((sum, item) => sum + item.value, 0);
    const avgDaily = displayedForecast.length ? (totalVolume / displayedForecast.length).toFixed(2) : 0;
    const peakDay = displayedForecast.reduce((max, item) => item.value > max.value ? item : max, {value: 0, date: ''});
    return { totalVolume, avgDaily, peakDay };
  })();

  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <div className="header-content">
          <div>
            <h1>Nostradamus</h1>
            <p>Платформа прогнозирования спроса</p>
          </div>
        </div>
      </header>

      <div className="dashboard-content">
        <aside className="sidebar">
          <div className="sidebar-top">
            <div className="upload-section">
              <h3>📁 История продаж</h3>
              <div className="file-upload">
                <input 
                  type="file" 
                  accept=".csv,.xlsx" 
                  onChange={handleFileChange}
                  id="fileInput"
                />
                <label htmlFor="fileInput">
                  {file ? file.name : 'Загрузить CSV файл'}
                </label>
                <small>Данные о продажах магазина</small>
              </div>
            </div>

          <div className="horizon-section">
            <h3>📅 Горизонт планирования</h3>
            <div className="slider-container">
              <label>Прогноз на: <strong>{forecastDays} дней</strong></label>
              <input 
                type="range" 
                min="1" 
                max="14" 
                value={forecastDays}
                onChange={(e) => setForecastDays(Number(e.target.value))}
              />
            </div>
          </div>
        </div>

          <div className="sidebar-bottom">
            <button 
              className="forecast-btn" 
              onClick={handleForecast}
              disabled={loading}
            >
              {loading ? 'Строим прогноз...' : 'Построить прогноз'}
            </button>

            {results && (
              <button 
                className="clear-btn"
                onClick={() => {
                  setResults(null);
                }}
              >
                Очистить результаты
              </button>
            )}
          </div>
        </aside>

        <main className="main-content">
          <h2>Дашборд магазина</h2>
          
          {results && (
            <>
              <div className="metrics-grid">
                <div className="metric-card">
                  <h4>Ожидаемый объем (за период)</h4>
                  <div className="metric-value">
                    {currentMetrics.totalVolume} шт
                  </div>
                  <small>Всего за выбранный горизонт</small>
                </div>

                <div className="metric-card">
                  <h4>Средний спрос</h4>
                  <div className="metric-value">
                    {currentMetrics.avgDaily} шт/день
                  </div>
                  <small>Ожидаемые ежедневные продажи</small>
                </div>

                <div className="metric-card">
                  <h4>Пиковый день продаж</h4>
                  <div className="metric-value">
                    {currentMetrics.peakDay.value} шт
                  </div>
                  <small>{currentMetrics.peakDay.date}</small>
                </div>
              </div>

              <div className="chart-section">
                <h3>График продаж</h3>
                <ResponsiveContainer width="100%" height={300}>
                  <LineChart data={prepareChartData()}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="date" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Line 
                      type="monotone" 
                      dataKey="historical" 
                      stroke="#8884d8" 
                      name="Исторические данные"
                    />
                    <Line 
                      type="monotone" 
                      dataKey="forecast" 
                      stroke="#82ca9d" 
                      name="Прогноз"
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="table-section">
                <h3>Таблица прогноза</h3>
                <table>
                  <thead>
                    <tr>
                      <th>Дата</th>
                      <th>Количество продаж</th>
                    </tr>
                  </thead>
                  <tbody>
                    {results.chart_data.forecast.slice(0, forecastDays).map((item, index) => (
                      <tr key={index}>
                        <td>{item.date}</td>
                        <td>{item.value}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}

          {!results && (
            <div className="empty-state">
              <p>📊 Загрузите CSV файл и постройте прогноз</p>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default Dashboard;