import { useState } from "react";

export default function CaseSubmission({ onSubmit }) {
  const [age, setAge] = useState("");
  const [sex, setSex] = useState("");
  const [historyText, setHistoryText] = useState("");
  const [clinicalText, setClinicalText] = useState("");
  const [medicalReport, setMedicalReport] = useState("");
  const [image, setImage] = useState(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState(null);
  const [validationError, setValidationError] = useState(null);

  function handleImageChange(event) {
    const file = event.target.files && event.target.files[0] ? event.target.files[0] : null;
    setImage(file);
    setImagePreviewUrl(file ? URL.createObjectURL(file) : null);
  }

  function handleSubmit(event) {
    event.preventDefault();

    if (!age || !sex) {
      setValidationError("Age and sex are required.");
      return;
    }
    if (!clinicalText.trim() && !medicalReport.trim() && !image) {
      setValidationError("Provide at least clinical text, a medical report, or an image.");
      return;
    }
    setValidationError(null);

    const formData = new FormData();
    formData.append("patient_age", age);
    formData.append("patient_sex", sex);
    if (clinicalText.trim()) formData.append("clinical_text", clinicalText.trim());
    if (medicalReport.trim()) formData.append("medical_report", medicalReport.trim());

    const historyList = historyText
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    if (historyList.length > 0) formData.append("history", JSON.stringify(historyList));

    if (image) formData.append("image", image);

    onSubmit(formData);
  }

  return (
    <div className="mx-auto max-w-2xl px-6 py-10">
      <header className="mb-8">
        <h1 className="text-2xl font-semibold text-slate-900">MedOrchestrate</h1>
        <p className="mt-1 text-sm text-slate-500">
          Clinical decision-support prototype for demonstration purposes only — not a substitute
          for clinical judgment.
        </p>
      </header>

      <form
        onSubmit={handleSubmit}
        className="space-y-6 rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
      >
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-slate-700" htmlFor="age">
              Age
            </label>
            <input
              id="age"
              type="number"
              min="0"
              value={age}
              onChange={(event) => setAge(event.target.value)}
              className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-slate-700" htmlFor="sex">
              Sex
            </label>
            <select
              id="sex"
              value={sex}
              onChange={(event) => setSex(event.target.value)}
              className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
            >
              <option value="">Select...</option>
              <option value="male">Male</option>
              <option value="female">Female</option>
              <option value="other">Other</option>
            </select>
          </div>
        </div>

        <div>
          <label className="block text-sm font-medium text-slate-700" htmlFor="history">
            History (comma-separated)
          </label>
          <input
            id="history"
            type="text"
            value={historyText}
            onChange={(event) => setHistoryText(event.target.value)}
            placeholder="e.g. hypertension, type 2 diabetes"
            className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
          />
        </div>

        <div>
          <label className="block text-sm font-medium text-slate-700" htmlFor="clinical-text">
            Clinical history / text
          </label>
          <textarea
            id="clinical-text"
            rows={4}
            value={clinicalText}
            onChange={(event) => setClinicalText(event.target.value)}
            placeholder="Presenting symptoms, history of present illness..."
            className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
          />
        </div>

        <div>
          <label className="block text-sm font-medium text-slate-700" htmlFor="medical-report">
            Medical report
          </label>
          <textarea
            id="medical-report"
            rows={4}
            value={medicalReport}
            onChange={(event) => setMedicalReport(event.target.value)}
            placeholder="Paste relevant report text..."
            className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
          />
        </div>

        <div>
          <label className="block text-sm font-medium text-slate-700" htmlFor="image">
            Medical image (optional)
          </label>
          <input
            id="image"
            type="file"
            accept="image/*"
            onChange={handleImageChange}
            className="mt-1 block text-sm text-slate-600 file:mr-3 file:rounded-md file:border-0 file:bg-slate-100 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-slate-700 hover:file:bg-slate-200"
          />
          {imagePreviewUrl && (
            <img
              src={imagePreviewUrl}
              alt="Selected upload preview"
              className="mt-3 h-40 w-40 rounded-md border border-slate-200 object-cover"
            />
          )}
        </div>

        {validationError && (
          <div className="rounded-md border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
            {validationError}
          </div>
        )}

        <button
          type="submit"
          className="w-full rounded-md bg-blue-600 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2"
        >
          Analyze Case
        </button>
      </form>
    </div>
  );
}
