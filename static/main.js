const predictForm = document.getElementById('predictForm');
const predictResult = document.getElementById('predictResult');
const featContainer = document.getElementById('featImportances');

predictForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const formData = new FormData(predictForm);
  const payload = Object.fromEntries(formData.entries());
  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Prediction failed');
    predictResult.innerHTML = `
      <div class="p-3 rounded-xl border">
        <div class="text-sm">Risk Level: <span class="font-semibold">${data.risk_level}</span></div>
        <div>Flood Probability: <span class="font-mono">${(data.probability*100).toFixed(2)}%</span></div>
        <div>Label: <span class="font-mono">${data.label}</span></div>
      </div>`;

    const imp = data.feature_importances || {};
    featContainer.innerHTML = '';
    Object.entries(imp).forEach(([k, v]) => {
      const pct = (v * 100).toFixed(1);
      const bar = document.createElement('div');
      bar.className = 'border rounded-xl p-3';
      bar.innerHTML = `<div class="text-xs">${k}</div>
                       <div class="w-full bg-gray-100 h-2 rounded"><div class="h-2 rounded" style="width:${pct}%"></div></div>
                       <div class="text-xs mt-1">${pct}%</div>`;
      featContainer.appendChild(bar);
    });
  } catch (err) {
    predictResult.innerHTML = `<div class="text-red-600">${err.message}</div>`;
  }
});

const trainForm = document.getElementById('trainForm');
const trainResult = document.getElementById('trainResult');
trainForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById('csvFile');
  if (!fileInput.files.length) {
    trainResult.textContent = 'Please choose a CSV file.';
    return;
  }
  const fd = new FormData();
  fd.append('file', fileInput.files[0]);
  try {
    const res = await fetch('/api/train', { method: 'POST', body: fd });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || 'Training failed');
    trainResult.innerHTML = `
      <div class="p-3 rounded-xl border">
        <div class="font-semibold">Model retrained successfully</div>
        <div class="text-xs">ROC-AUC: ${data.metrics.roc_auc}, Acc: ${data.metrics.accuracy}, P: ${data.metrics.precision}, R: ${data.metrics.recall}, F1: ${data.metrics.f1}</div>
      </div>`;
  } catch (err) {
    trainResult.innerHTML = `<div class="text-red-600">${err.message}</div>`;
  }
});