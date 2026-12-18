import AnomalyChart from "./AnomalyChart";
import LogTable from "./LogTable";
import AlertPanel from "./AlertPanel";

function Dashboard() {
  return (
    <section>
      <AnomalyChart />
      <LogTable />
      <AlertPanel />
    </section>
  );
}

export default Dashboard;
