import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "http://127.0.0.1:8001/api",
  timeout: 30000,
});

export function getErrorMessage(error) {
  const detail = error.response?.data?.detail;
  if (Array.isArray(detail)) {
    return detail.map((item) => item.msg || item.message || String(item)).join("; ");
  }
  if (typeof detail === "string") return detail;
  if (detail) return JSON.stringify(detail);
  if (error.code === "ERR_NETWORK") return "The prediction API could not be reached. Start the backend service and try again.";
  return error.message || "Something went wrong.";
}

export default api;
