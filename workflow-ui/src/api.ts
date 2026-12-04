import type { FetchJson } from "./store";

/** GET, or POST when a body is given. Throws an Error with a readable message on network or HTTP failure. */
export const fetchJson: FetchJson = async (path, body) => {
  let r: Response;
  try {
    r = await fetch(path, body === undefined ? undefined
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw new Error("Không kết nối được máy chủ");
  }
  if (!r.ok) throw new Error(`Lỗi ${r.status} khi gọi ${path.split("?")[0]}`);
  return r.json();
};
